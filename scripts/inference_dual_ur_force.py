#!/usr/bin/env python3
"""Run a pi0.5 policy on dual URs using the VR dataset's absolute tool0 targets."""

import argparse
from bisect import bisect_right
from contextlib import ExitStack
from functools import cached_property
import dataclasses
import json
import logging
import os
from pathlib import Path
import queue
import select
import sys
import termios
import threading
import time
import tty

import numpy as np
from openpi_client import image_tools
from scipy.spatial.transform import Rotation as R
import yaml

if __package__:
    from .recorder_dual_ur import Recorder
else:
    from recorder_dual_ur import Recorder

logging.basicConfig(level=logging.INFO, format="%(message)s")
ARMS = ("left", "right")
PAYLOAD_SETTLE_TIME_S = 0.25
FT_ZERO_SETTLE_TIME_S = 0.50


# Columns follow dry_and_seal_sample_vials_20261209_v01/meta/info.json.
def _state_columns():
    columns = []

    def add(side, field, size):
        columns.extend((side, field, axis) for axis in range(size))

    for side in ARMS:
        for field in ("ee_pose", "ee_speed", "ee_wrench"):
            add(side, field, 6)
        add(side, "gripper_position", 1)
    for side in ARMS:
        add(side, "joint_positions", 6)
    for side in ARMS:
        add(side, "gripper_raw_bin", 1)
        add(side, "gripper_action_bin", 1)
    for field in ("joint_velocities", "joint_accelerations", "joint_torques"):
        for side in ARMS:
            add(side, field, 6)
    for side in ARMS:
        add(side, "tool_accelerometer", 3)
    return tuple(columns)


STATE_COLUMNS = _state_columns()


def observation_indices(value):
    if value is None:
        return list(range(1, len(STATE_COLUMNS) + 1))
    if isinstance(value, str):
        value = [int(index) for index in value.split(",")]
    if (
        not isinstance(value, list)
        or not value
        or any(type(index) is not int or not 1 <= index <= len(STATE_COLUMNS) for index in value)
    ):
        raise ValueError("obs_indices must contain 1-based indices between 1 and 96")
    return value


def shift_wrench(wrench, lever):
    return np.r_[wrench[:3], wrench[3:] + np.cross(lever, wrench[:3])]


class ArmFeedback:
    """One fresh RTDE snapshot. Evaluate only selected signals and their dependencies."""

    def __init__(self, arm):
        self.arm = arm

    @cached_property
    def tcp_pose(self):
        return np.asarray(self.arm.receiver.getActualTCPPose())

    @cached_property
    def ee_pose(self):
        offset = np.asarray(self.arm.controller.getTCPOffset())
        rotation = R.from_rotvec(self.tcp_pose[3:]) * R.from_rotvec(offset[3:]).inv()
        return np.r_[self.tcp_pose[:3] - rotation.apply(offset[:3]), rotation.as_rotvec()]

    @cached_property
    def lever(self):
        return self.tcp_pose[:3] - self.ee_pose[:3]

    @cached_property
    def ee_speed(self):
        speed = np.asarray(self.arm.receiver.getActualTCPSpeed())
        return np.r_[speed[:3] - np.cross(speed[3:], self.lever), speed[3:]]

    @cached_property
    def ee_wrench(self):
        return shift_wrench(self.arm.receiver.getActualTCPForce(), self.lever)

    @cached_property
    def gripper_position(self):
        return (self.arm.gripper_feedback,)

    @cached_property
    def gripper_raw_bin(self):
        return (float(self.gripper_position[0] > self.arm.gripper_settings["gripper_bin_threshold"]),)

    @cached_property
    def gripper_action_bin(self):
        # Historical dataset field name. VR records the last device command, including 0.5.
        return (self.arm.last_gripper_command,)

    @cached_property
    def joint_positions(self):
        return self.arm.receiver.getActualQ()

    @cached_property
    def joint_velocities(self):
        return self.arm.receiver.getActualQd()

    @cached_property
    def joint_accelerations(self):
        return self.arm.receiver.getTargetQdd()

    @cached_property
    def joint_torques(self):
        return self.arm.controller.getJointTorques()

    @cached_property
    def tool_accelerometer(self):
        return self.arm.receiver.getActualToolAccelerometer()


class VRArm:
    def __init__(self, side, settings):
        self.side = side
        self.settings = settings
        self.gripper_settings = settings["gripper"]
        self.position_thresholds = self.gripper_settings.get("position_thresholds")
        if self.position_thresholds is not None:
            lower, upper = self.position_thresholds
            if not 0 < lower < upper < 1 or self.gripper_settings.get("close_threshold") is not None:
                raise ValueError("position_thresholds requires two increasing values inside (0, 1) and no close_threshold")
        self.force = settings["force_mode"]
        self.payload = settings["payload"][side]
        self.controller = self.receiver = self.gripper = None
        self.force_active = False
        self.last_gripper_command = 1.0
        self.gripper_feedback = None
        self._gripper_request = (settings["open_position"], 0, False)
        self._gripper_reset_done = 0
        self._gripper_error = None
        self._gripper_condition = threading.Condition()
        self._gripper_stop = threading.Event()
        self._gripper_thread = None

    def connect(self):
        from rtde_control import RTDEControlInterface
        from rtde_receive import RTDEReceiveInterface

        ip = self.settings[f"{self.side}_robot_ip"]
        self.receiver = RTDEReceiveInterface(ip)
        self.controller = RTDEControlInterface(ip)
        if len(self.receiver.getActualQ()) != 6:
            raise RuntimeError(f"Invalid joint feedback from {self.side} UR")
        if not self.settings["debug"] and self.controller.forceModeSetGainScaling(self.force["gain_scale"]) is False:
            raise RuntimeError(f"Could not set force gain on {self.side} UR")
        self.set_payload()

    def set_payload(self):
        if self.controller.setPayload(self.payload["mass"], self.payload["cog"]) is False:
            raise RuntimeError(f"Could not set payload on {self.side} UR")

    def connect_gripper(self, read_feedback):
        if self.gripper_settings["use_gripper"]:
            from pyDHgripper import PGE

            self.gripper = PGE(self.gripper_settings[f"{self.side}_gripper_port"])
            self.gripper.init_feedback()
            self.gripper.set_force(self.gripper_settings[f"{self.side}_gripper_force"])
            self.gripper.set_vel(self.gripper_settings[f"{self.side}_gripper_speed"])
            self._gripper_thread = threading.Thread(target=self._gripper_loop, args=(read_feedback,), daemon=True)
            self._gripper_thread.start()

    def set_gripper(self, target, *, reset=False, confirm_position=False):
        if self.gripper is None:
            return
        with self._gripper_condition:
            self._check_gripper_error()
            self._gripper_request = (target, self._gripper_request[1] + int(reset), confirm_position)

    def _check_gripper_error(self):
        if self._gripper_error is not None:
            raise RuntimeError(f"{self.side} gripper I/O failed") from self._gripper_error

    def wait_for_gripper_reset(self):
        if self.gripper is None:
            return
        with self._gripper_condition:
            ready = self._gripper_condition.wait_for(
                lambda: self._gripper_reset_done == self._gripper_request[1] or self._gripper_error is not None,
                timeout=5,
            )
            self._check_gripper_error()
            if not ready:
                raise RuntimeError(f"{self.side} gripper did not acknowledge reset")

    def _gripper_loop(self, read_feedback):
        # A serial transaction can exceed one 15 Hz action period. Run one worker per gripper, as in VR.
        sent_generation = 0
        try:
            while not self._gripper_stop.is_set():
                with self._gripper_condition:
                    target, generation, confirm_position = self._gripper_request
                resetting = generation != self._gripper_reset_done
                self._write_gripper(target, generation != sent_generation)
                sent_generation = generation
                check_position = resetting and confirm_position
                if read_feedback or check_position:
                    device_position = self.gripper.read_pos()
                    position = device_position / 1000.0
                    self.gripper_feedback = 1 - position if self.gripper_settings["gripper_reverse"] else position
                if resetting and (not check_position or device_position == int(1000 * self.last_gripper_command)):
                    with self._gripper_condition:
                        self._gripper_reset_done = generation
                        self._gripper_condition.notify_all()
                self._gripper_stop.wait(0.01)
        except Exception as exc:
            with self._gripper_condition:
                self._gripper_error = exc
                self._gripper_condition.notify_all()

    def _write_gripper(self, target, reset):
        command = float(np.clip(target, 0, 1))
        if self.position_thresholds is not None:
            command = 0.5 * bisect_right(self.position_thresholds, command)
        elif self.gripper_settings.get("close_threshold") is not None:
            command = float(target >= self.gripper_settings["close_threshold"])
        if self.gripper_settings["gripper_reverse"]:
            command = 1.0 - command
        if reset or command != self.last_gripper_command:
            self.gripper.set_pos(val=int(1000 * command), blocking=False)
            self.last_gripper_command = command

    def send_force(self, target):
        if self.settings["debug"]:
            return
        start = self.controller.initPeriod()
        measured = ArmFeedback(self)
        pose, speed = measured.ee_pose, measured.ee_speed
        cfg = self.force
        translation_error = np.clip(target[:3] - pose[:3], -cfg["pos_delta"], cfg["pos_delta"])
        damping = np.clip(-speed[:3], -cfg["vel_delta"], cfg["vel_delta"])
        force = cfg["kp"] * translation_error + cfg["kd"] * damping
        rotation_error = (R.from_rotvec(target[3:]) * R.from_rotvec(pose[3:]).inv()).as_rotvec()
        if np.linalg.norm(rotation_error) > np.deg2rad(cfg["rot_error_cutoff_deg"]):
            rotation_error = np.zeros(3)
        torque = cfg["kp_rot"] * rotation_error - cfg["kd_rot"] * speed[3:]
        wrench = shift_wrench(np.r_[force, torque], -measured.lever)
        self.force_active = True
        if self.controller.forceMode([0.0] * 6, cfg["select_vector"], wrench, 2, cfg["force_limit"]) is False:
            raise RuntimeError(f"forceMode failed on {self.side} UR")
        self.controller.waitPeriod(start)

    def stop_force(self):
        if self.force_active:
            if self.controller.forceModeStop() is False:
                raise RuntimeError(f"Could not stop force mode on {self.side} UR")
            self.force_active = False

    def disconnect(self):
        self._gripper_stop.set()
        with ExitStack() as cleanup:
            for interface in (self.receiver, self.controller):
                if interface is not None:
                    cleanup.callback(interface.disconnect)
            if self.gripper is not None:
                cleanup.callback(self.gripper.ser.close)
            if self._gripper_thread is not None:
                cleanup.callback(self._gripper_thread.join)
            self.stop_force()


class ForceRecorder(Recorder):
    """Record the selected observation and executed 14D rows alongside the three videos."""

    def __init__(self, *, result_path, experiment, policy_location, **kwargs):
        super().__init__(**kwargs)
        self.result_path = result_path
        self.experiment = experiment
        self.policy_location = policy_location
        self.episode_results = []
        self.write_results()

    def write_results(self):
        successes = sum(ep["completed"] for ep in self.episode_results)
        count = len(self.episode_results)
        result = {
            "experiment": self.experiment,
            "evaluation": "openpi-native",
            "policy_location": self.policy_location,
            "episodes": self.episode_results,
            "summary": {
                "episode_count": count,
                "success_count": successes,
                "success_rate": successes / count if count else 0.0,
            },
        }
        temporary = self.result_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.result_path)

    def _logger_thread(self):
        while True:
            data = self.queue_log.get()
            try:
                with self.log_path.open("a", encoding="utf-8") as stream:
                    yaml.safe_dump(data, stream, explicit_start=True, sort_keys=False)
            except (OSError, yaml.YAMLError):
                logging.exception("Could not write inference log %s", self.log_path)
            finally:
                self.queue_log.task_done()

    def submit_actions(self, actions, infer_time, prompt, state, **extra):
        rows = np.asarray(actions, dtype=float)
        record = dict(
            infer_time=infer_time,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            prompt=prompt,
            state=np.round(state.astype(float), 6).tolist(),
            actions=rows.round(6).tolist(),
            **extra,
        )
        try:
            self.queue_log.put_nowait(record)
        except queue.Full:
            pass

    def submit_episode_result(self, **result):
        result["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.episode_results.append(result)
        self.write_results()
        self.queue_log.put({"episode_result": result})

    def submit_episode_summary(self, **extra):
        episodes = self.episode_results
        durations = [ep["duration_sec"] for ep in episodes if ep["completed"]]
        summary = dict(
            total_episodes=len(episodes),
            completed_episodes=len(durations),
            incomplete_episodes=len(episodes) - len(durations),
            success_rate=len(durations) / len(episodes) if episodes else 0.0,
            average_completed_duration_sec=float(np.mean(durations)) if durations else 0.0,
            episodes=episodes,
            **extra,
        )
        if episodes:
            from matplotlib.figure import Figure

            figure = Figure(figsize=(8, 4), layout="constrained")
            axes = figure.subplots()
            for completed, label, color in ((True, "Success", "tab:green"), (False, "Failure", "tab:red")):
                series = [ep for ep in episodes if ep["completed"] == completed]
                axes.scatter(
                    [ep["episode_index"] for ep in series],
                    [ep["duration_sec"] for ep in series],
                    color=color,
                    label=label,
                )
            axes.set(xlabel="Episode", ylabel="Duration (s)")
            axes.legend()
            path = self.log_path.parent.parent / "ep_img" / f"{self.log_path.stem}_episode_time.png"
            path.parent.mkdir(exist_ok=True)
            figure.savefig(path)
            summary["episode_plot"] = str(path)
        self.queue_log.put({"episode_summary": summary})
        self.queue_log.join()


class DualInference:
    """Run one policy over two independent UR5e controller/gripper stacks."""

    def __init__(self, config_path: Path, obs_indices=None):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        model = cfg["model"]
        robot = cfg["robot"]
        self.policy_settings = cfg.get("policy", {})
        location = self.policy_settings.get("location", "local")
        if location not in ("local", "server"):
            raise ValueError("policy.location must be local or server")
        self.remote_policy = location == "server"
        if robot["control_space"] != "force":
            raise ValueError("This entry point executes VR absolute tool0 targets in force mode")
        self.robot_settings = robot
        self.arms = {side: VRArm(side, robot) for side in ARMS}
        self.action_fps = float(cfg["fps"])
        self.action_horizon = int(robot["action_horizon"])
        if self.action_horizon <= 0 or not np.isfinite(self.action_fps) or self.action_fps <= 0:
            raise ValueError("action_horizon and fps must be positive")
        if obs_indices is None:
            obs_indices = os.environ.get("OBS_INDICES") or model.get("obs_indices")
        self.obs_indices = observation_indices(obs_indices)
        self.selected_columns = [STATE_COLUMNS[i - 1] for i in self.obs_indices]
        if not robot["gripper"]["use_gripper"] and any(
            field.startswith("gripper") for _, field, _ in self.selected_columns
        ):
            raise ValueError("Selected gripper state requires use_gripper=true")
        logging.info("1-based policy observation columns: %s", self.obs_indices)
        if not self.remote_policy:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.policy_settings.get("cuda_visible_devices", "0"))
            from openpi.training import config as training_config

            self.model_config = training_config.get_config(model["name"])
            # Keep the training config's output transform. It uses the exact selected
            # state layout supplied during training to restore absolute robot targets.
            checkpoint_root = Path(model["checkpoint_dir"]).expanduser()
            step = model.get("checkpoint_step")
            if step not in (None, 0, "0") and checkpoint_root.name != str(step):
                checkpoint_root = checkpoint_root / str(step)
            self.checkpoint_dir = self._resolve_actor_checkpoint_dir(checkpoint_root)
            self.sample_steps = int(model.get("sample_steps", 10))
            self._load_checkpoint_stats()

        cam = cfg["cameras"]
        self.left_wrist_cam_serial = cam["left_wrist_cam_serial"]
        self.right_wrist_cam_serial = cam["right_wrist_cam_serial"]
        self.exterior_cam_serial = cam["exterior_cam_serial"]
        self.cam_fps = int(cfg["fps"])
        self.cam_width = cam.get("width", 640)
        self.cam_height = cam.get("height", 480)

        video = cfg["video"]
        self.video_fps = video.get("fps", 7)
        self.visualize = video["visualize"]
        record = cfg.get("record", {})
        self.num_episodes = record.get("num_episodes", 10)
        self.ep_timeout = record.get("episode_timeout_sec", 30)
        self.show_action_fps = record.get("show_action_fps", False)
        self.show_inference_fps = record.get("show_inference_fps", False)
        self.show_time = record.get("show_time", False)

        self.task_description = cfg["task"]["description"]

        time_str = time.strftime("%Y%m%d-%H%M%S")
        time_path = time.strftime("%Y%m%d")
        base_dir = Path(cfg.get("output_root", "./results")).expanduser() / cfg["experiment"]["name"] / "openpi-native"
        log_dir = base_dir / "logs"
        video_dir = base_dir / "videos" / time_path
        (log_dir / "all_logs").mkdir(parents=True, exist_ok=True)
        video_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "all_logs" / f"log_dual_{time_str}.yaml"
        latest = log_dir / "latest_dual.yaml"
        latest.unlink(missing_ok=True)
        latest.symlink_to(log_path.resolve())
        self.recorder = ForceRecorder(
            result_path=base_dir / f"{time_str}.json",
            experiment=cfg["experiment"]["name"],
            policy_location=location,
            log_path=log_path,
            video_path=[
                video_dir / f"left_wrist_{time_str}.mp4",
                video_dir / f"right_wrist_{time_str}.mp4",
                video_dir / f"exterior_{time_str}.mp4",
            ],
            display_fps=self.video_fps,
            visualize=self.visualize,
        )

        self.cameras = None
        self._ep_start = None
        self._ep_idx = 1
        self._ep_steps = 0
        self._ep_done = False
        self._success_episodes = 0
        self._failed_episodes = 0
        self._reset_requested = threading.Event()
        self._success_requested = threading.Event()
        self._keyboard_listener_stop = threading.Event()
        self._keyboard_listener_thread = None
        self._episode_time_printer_stop = None
        self._episode_time_printer_thread = None

    def connect_cameras(self):
        from lerobot.cameras import make_cameras_from_configs
        from lerobot.cameras.configs import ColorMode, Cv2Rotation
        from lerobot.cameras.realsense.camera_realsense import RealSenseCameraConfig

        logging.info("\n===== [CAM] Initializing three RealSense cameras =====")
        serials = {
            "left_wrist_image": self.left_wrist_cam_serial,
            "right_wrist_image": self.right_wrist_cam_serial,
            "exterior_image": self.exterior_cam_serial,
        }
        camera_config = {
            name: RealSenseCameraConfig(
                serial_number_or_name=serial_number,
                fps=self.cam_fps,
                width=self.cam_width,
                height=self.cam_height,
                color_mode=ColorMode.RGB,
                use_depth=False,
                rotation=Cv2Rotation.NO_ROTATION,
            )
            for name, serial_number in serials.items()
        }
        self.cameras = make_cameras_from_configs(camera_config)
        for name, camera in self.cameras.items():
            camera.connect()
            logging.info("[CAM] %s connected successfully.", name)
        logging.info("===== [CAM] Three cameras initialized successfully =====\n")

    def move_to_init_joints(self):
        if self.robot_settings["debug"]:
            return
        for arm in self.arms.values():
            arm.stop_force()
            arm.controller.servoStop()
        for side, arm in self.arms.items():
            if (
                arm.controller.moveJ(
                    self.robot_settings[f"{side}_init_joints"],
                    self.robot_settings["reset_joint_speed"],
                    self.robot_settings["reset_joint_acceleration"],
                )
                is False
            ):
                raise RuntimeError(f"Could not reset {side} UR")

    def open_grippers(self):
        for arm in self.arms.values():
            arm.set_gripper(self.robot_settings["open_position"], reset=True)
        for arm in self.arms.values():
            arm.wait_for_gripper_reset()

    def reset_ft(self):
        if not self.robot_settings["debug"]:
            time.sleep(0.5)
            for arm in self.arms.values():
                arm.set_payload()
            time.sleep(PAYLOAD_SETTLE_TIME_S)
            for arm in self.arms.values():
                if arm.controller.zeroFtSensor() is False:
                    raise RuntimeError(f"Could not zero F/T on {arm.side} UR")
            time.sleep(FT_ZERO_SETTLE_TIME_S)

    def reset_episode(self, *, manual_release=False):
        self.move_to_init_joints()
        if manual_release:
            for side, label in (("right", "右"), ("left", "左")):
                arm = self.arms[side]
                if arm.gripper is not None:
                    input(f"按回车打开{label}夹爪…")
                    arm.set_gripper(self.robot_settings["open_position"], reset=True, confirm_position=True)
                    arm.wait_for_gripper_reset()
        else:
            self.open_grippers()
        self.reset_ft()

    def get_obs_state(self):
        snapshots = {side: ArmFeedback(arm) for side, arm in self.arms.items()}
        state = np.array(
            [getattr(snapshots[side], field)[axis] for side, field, axis in self.selected_columns], dtype=np.float32
        )
        if not np.isfinite(state).all():
            raise ValueError("Non-finite selected robot feedback")
        obs = {"observation/state": state, "prompt": self.task_description}
        for name, camera in self.cameras.items():
            obs[f"observation/{name}"] = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(camera.read(), 224, 224)
            )
        return obs

    def execute_actions(self, actions):
        actions = np.asarray(actions, dtype=float)
        if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != 14:
            raise ValueError(f"Expected absolute EE targets with shape (T, 14), got {actions.shape}")
        rows = actions[: self.action_horizon]
        if not np.isfinite(rows).all():
            raise ValueError("Non-finite absolute target in policy output")
        for row in rows:
            started = time.perf_counter()
            self.arms["left"].send_force(row[:6])
            self.arms["right"].send_force(row[7:13])
            self.arms["left"].set_gripper(row[6])
            self.arms["right"].set_gripper(row[13])
            remaining = 1 / self.action_fps - (time.perf_counter() - started)
            if remaining > 0:
                time.sleep(remaining)
            if self.show_action_fps:
                logging.info("[ACTION] %.2f Hz", 1 / (time.perf_counter() - started))

    def _prepare_inference(self):
        policy = self._create_openpi_policy()
        for arm in self.arms.values():
            arm.connect()
        self.move_to_init_joints()
        for side, arm in self.arms.items():
            read_feedback = any(
                s == side and field in ("gripper_position", "gripper_raw_bin") for s, field, _ in self.selected_columns
            )
            arm.connect_gripper(read_feedback)
        self.connect_cameras()
        self.open_grippers()
        self.reset_ft()
        return policy

    @staticmethod
    def _resolve_actor_checkpoint_dir(path):
        path = path.resolve()
        if (path / "params").is_dir():
            return path
        if path.is_dir():
            steps = [p for p in path.iterdir() if p.name.isdigit() and (p / "params").is_dir()]
            if steps:
                return max(steps, key=lambda p: int(p.name))
        raise FileNotFoundError(f"No OpenPI checkpoint with params/ found at {path}")

    def _load_checkpoint_stats(self):
        from openpi.shared import normalize

        assets = self.checkpoint_dir / "assets"
        paths = sorted(assets.rglob("norm_stats.json"))
        if not paths:
            raise FileNotFoundError(f"No norm_stats.json found in {assets}")
        if len(paths) > 1:
            expected = (
                assets / (self.model_config.data.assets.asset_id or self.model_config.data.repo_id) / "norm_stats.json"
            )
            if expected not in paths:
                raise ValueError(f"Several normalization assets in {assets}, expected {expected}")
            paths = [expected]
        self.norm_stats_path = paths[0]
        self.norm_stats = normalize.load(self.norm_stats_path.parent)
        state_dim = self.norm_stats["state"].mean.size
        action_dim = self.norm_stats["actions"].mean.size
        if state_dim != len(self.obs_indices) or action_dim != 14:
            raise ValueError(
                f"{self.norm_stats_path}: state/action widths {state_dim}/{action_dim}, "
                f"expected {len(self.obs_indices)}/14. Check the training OBS_INDICES and checkpoint."
            )
        data = self.model_config.data
        data_assets = dataclasses.replace(
            data.assets, assets_dir=str(assets), asset_id=self.norm_stats_path.parent.relative_to(assets).as_posix()
        )
        self.model_config = dataclasses.replace(self.model_config, data=dataclasses.replace(data, assets=data_assets))

    def _create_openpi_policy(self):
        if self.remote_policy:
            from openpi_client.websocket_client_policy import WebsocketClientPolicy

            return WebsocketClientPolicy(
                host=self.policy_settings.get("host", "127.0.0.1"), port=int(self.policy_settings.get("port", 8000))
            )

        from openpi.policies import policy_config

        return policy_config.create_trained_policy(
            self.model_config,
            self.checkpoint_dir,
            norm_stats=self.norm_stats,
            sample_kwargs={"num_steps": self.sample_steps},
        )

    @staticmethod
    def _read_double_key(stop=None, *, prompt=None):
        """Read one double Enter/Space without buffering subsequent input prompts."""
        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd) if os.isatty(fd) else None
        previous = None
        previous_time = 0.0
        try:
            if saved is not None:
                tty.setcbreak(fd)
            if prompt:
                print(prompt, flush=True)
            while stop is None or not stop.is_set():
                if not select.select([fd], [], [], 0.05)[0]:
                    continue
                key = os.read(fd, 1)
                if not key:
                    return None
                key = b"\n" if key == b"\r" else key
                now = time.monotonic()
                if key in (b"\n", b" ") and key == previous and now - previous_time <= 0.5:
                    return "enter" if key == b"\n" else "space"
                previous, previous_time = key, now
        finally:
            if saved is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, saved)

    def _keyboard_episode_control_listener(self):
        choice = self._read_double_key(self._keyboard_listener_stop)
        if choice == "enter":
            self._reset_requested.set()
        elif choice == "space":
            self._success_requested.set()

    def _start_keyboard_episode_control_listener(self):
        self._reset_requested.clear()
        self._success_requested.clear()
        self._keyboard_listener_stop.clear()
        self._keyboard_listener_thread = threading.Thread(target=self._keyboard_episode_control_listener, daemon=True)
        self._keyboard_listener_thread.start()
        logging.info("[EPISODE] Double Enter marks failure/reset; double Space marks success.")

    def _stop_keyboard_episode_control_listener(self):
        self._keyboard_listener_stop.set()
        if self._keyboard_listener_thread is not None:
            self._keyboard_listener_thread.join()
            self._keyboard_listener_thread = None

    def _wait_for_next_episode_start(self):
        input(f"Press Enter to start episode {self._ep_idx}...")

    def _print_episode_time_every_second(
        self,
        episode_index: int,
        started_at: float,
        stop_event: threading.Event,
    ):
        next_elapsed_sec = 1
        while True:
            wait_sec = started_at + next_elapsed_sec - time.perf_counter()
            if stop_event.wait(max(wait_sec, 0.0)):
                return
            elapsed_sec = int(time.perf_counter() - started_at)
            if elapsed_sec <= 0:
                next_elapsed_sec = 1
                continue
            print(f"[TIME] Episode {episode_index} elapsed: {elapsed_sec}s", flush=True)
            next_elapsed_sec = elapsed_sec + 1

    def _start_episode_time_printer(self):
        if not self.show_time or self._ep_start is None:
            return

        self._stop_episode_time_printer()
        stop_event = threading.Event()
        thread = threading.Thread(
            target=self._print_episode_time_every_second,
            args=(self._ep_idx, self._ep_start, stop_event),
            daemon=True,
        )
        self._episode_time_printer_stop = stop_event
        self._episode_time_printer_thread = thread
        thread.start()

    def _stop_episode_time_printer(self):
        stop_event = self._episode_time_printer_stop
        thread = self._episode_time_printer_thread
        if stop_event is not None:
            stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.2)
        self._episode_time_printer_stop = None
        self._episode_time_printer_thread = None

    def _start_episode(self):
        self._stop_episode_time_printer()
        self._ep_start = time.perf_counter()
        self._ep_steps = 0
        self._ep_done = False
        self._start_episode_time_printer()

    def _submit_step(self, result, obs, infer_idx: int):
        robot_actions = np.asarray(result["actions"])
        self.execute_actions(robot_actions)
        self._ep_steps += 1
        self.recorder.submit_actions(
            robot_actions[: self.action_horizon],
            infer_idx,
            obs["prompt"],
            state=obs["observation/state"],
            obs_indices=self.obs_indices,
            episode_index=self._ep_idx,
            episode_action_count=self._ep_steps,
            action_horizon=self.action_horizon,
        )
        self.recorder.submit_obs(obs)

    def _submit_episode(self, status: str, completed: bool, **extra):
        duration = time.perf_counter() - self._ep_start
        self.recorder.submit_episode_result(
            episode_index=self._ep_idx,
            duration_sec=duration,
            status=status,
            action_batches=self._ep_steps,
            completed=completed,
            **extra,
        )
        if completed:
            self._success_episodes += 1
        else:
            self._failed_episodes += 1

        total_ended = self._success_episodes + self._failed_episodes
        success_rate = self._success_episodes / total_ended
        failure_rate = self._failed_episodes / total_ended
        logging.info(
            f"[EPISODE] Success/failure ratio after episode {self._ep_idx}: "
            f"success {self._success_episodes}/{total_ended} ({success_rate:.1%}), "
            f"failure {self._failed_episodes}/{total_ended} ({failure_rate:.1%})"
        )
        self._ep_done = True
        self._stop_episode_time_printer()

    def _finish_episode_if_needed(self) -> bool:
        manual_release = self._reset_requested.is_set()
        if manual_release:
            self._reset_requested.clear()
            self._success_requested.clear()
            logging.info("[RESET] Restarting current episode from initial pose.")
            self._submit_episode("keyboard_reset", completed=False, reason="enter")
        elif self._success_requested.is_set():
            self._success_requested.clear()
            self._submit_episode("manual_success", completed=True, reason="double_space")
        elif time.perf_counter() - self._ep_start >= self.ep_timeout:
            logging.info(f"[RESET] Episode timeout ({self.ep_timeout}s). Restarting current episode.")
            self._submit_episode("timeout", completed=False, reason="episode_timeout")
        else:
            return False

        if self._ep_idx >= self.num_episodes:
            self._ep_idx += 1
            return True

        self._ep_idx += 1
        self._stop_keyboard_episode_control_listener()
        self.reset_episode(manual_release=manual_release)
        self._wait_for_next_episode_start()
        self._start_keyboard_episode_control_listener()
        self._start_episode()
        return True

    def _close_episode_on_exit(self):
        if self._ep_steps > 0 and not self._ep_done:
            duration = time.perf_counter() - self._ep_start
            logging.info(f"[EPISODE] Episode {self._ep_idx} interrupted: {duration:.1f}s")

    def _ask_save_video(self):
        try:
            ans = input("Save recorded videos before exiting? [Y/n]: ").strip().lower()
            if ans in ("", "y", "yes"):
                logging.info("[INFO] Saving recorded videos before exiting...")
                self.recorder.save_video()
        except Exception as e:
            logging.error(f"[ERROR] Failed to save videos: {e}")

    def run(self):
        """Main pipeline: connect robot, cameras, and run inference."""
        reset_on_exit = False
        interrupted = False
        try:
            policy = self._prepare_inference()
            reset_on_exit = True
            obs = self.get_obs_state()
            logging.info("Warming up policy with %d state values", len(obs["observation/state"]))
            policy.infer(obs)
            input("Press Enter to start inference...")
            infer_idx = 1
            self._start_keyboard_episode_control_listener()
            self._start_episode()
            logging.info("========== Starting Inference Loop ==========")
            while self._ep_idx <= self.num_episodes:
                loop_start = time.perf_counter()
                obs_start = time.perf_counter()
                obs = self.get_obs_state()
                obs_elapsed = time.perf_counter() - obs_start
                infer_start = time.perf_counter()
                result = policy.infer(obs)
                infer_elapsed = time.perf_counter() - infer_start
                submit_start = time.perf_counter()
                self._submit_step(result, obs, infer_idx)
                submit_elapsed = time.perf_counter() - submit_start
                self._finish_episode_if_needed()
                if self.show_inference_fps:
                    loop_elapsed = time.perf_counter() - loop_start
                    logging.info(
                        f"[STATE] Inference loop rate: {1 / loop_elapsed:.1f} HZ "
                        f"(loop={loop_elapsed:.4f}s, get_obs={obs_elapsed:.4f}s, "
                        f"infer={infer_elapsed:.4f}s, submit_step={submit_elapsed:.4f}s)"
                    )
                infer_idx += 1
            logging.info(f"[INFO] Finished {self.num_episodes} inference episodes.")
        except KeyboardInterrupt:
            interrupted = True
        except Exception:
            reset_on_exit = False
            raise
        finally:
            with ExitStack() as cleanup:
                for camera in (self.cameras or {}).values():
                    if camera.is_connected:
                        cleanup.callback(camera.disconnect)
                for arm in self.arms.values():
                    cleanup.callback(arm.disconnect)
                # Release force on both arms before waiting for serial workers or moving home.
                with ExitStack() as stop:
                    for arm in self.arms.values():
                        stop.callback(arm.stop_force)
                self._stop_keyboard_episode_control_listener()
                self._close_episode_on_exit()
                self._stop_episode_time_printer()
                if reset_on_exit:
                    choice = "space"
                    if interrupted:
                        choice = self._read_double_key(
                            prompt="退出复位：双击回车，先回初始位姿，再依次按回车打开右、左夹爪；"
                            "双击空格，先回初始位姿再打开双夹爪。"
                        )
                    if choice is not None:
                        self.reset_episode(manual_release=choice == "enter")
            self.recorder.submit_episode_summary(action_horizon=self.action_horizon, description=self.task_description)

        self._ask_save_video()


def main():
    parser = argparse.ArgumentParser(description="Run dual UR5e inference with a VR-trained OpenPI checkpoint.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config" / "cfg_dual_ur_force.yaml",
        help="Path to the dual-UR VR inference YAML config.",
    )
    parser.add_argument(
        "--obs-indices", help="1-based comma-separated training state indices (overrides OBS_INDICES and YAML)"
    )
    args = parser.parse_args()
    DualInference(args.config, args.obs_indices).run()


if __name__ == "__main__":
    main()
