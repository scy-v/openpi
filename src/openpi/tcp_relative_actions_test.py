import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openpi import transforms
from openpi.training import config


@pytest.mark.parametrize("action_dim", [14, 32])
def test_base_frame_rotation_and_round_trip(action_dim):
    rng = np.random.default_rng(7)
    state = rng.normal(size=26).astype(np.float32)
    actions = rng.normal(size=(50, action_dim)).astype(np.float32)
    original = actions.copy()
    delta = transforms.TCPRelativeActions()({"state": state, "actions": actions})

    for offset in (0, 7):
        pos = slice(offset, offset + 3)
        rot = slice(offset + 3, offset + 6)
        # Check multiplication order independently in matrix form, with noncommuting rotations.
        expected = Rotation.from_rotvec(actions[:, rot]).as_matrix() @ Rotation.from_rotvec(state[rot]).as_matrix().T
        np.testing.assert_allclose(Rotation.from_rotvec(delta["actions"][:, rot]).as_matrix(), expected, atol=3e-7)
        np.testing.assert_allclose(delta["actions"][:, pos], actions[:, pos] - state[pos], atol=3e-7)

    restored = transforms.TCPRelativeActions(inverse=True)(delta)
    for offset in (0, 7):
        pos = slice(offset, offset + 3)
        rot = slice(offset + 3, offset + 6)
        np.testing.assert_allclose(restored["actions"][:, pos], actions[:, pos], atol=3e-7)
        np.testing.assert_allclose(
            Rotation.from_rotvec(restored["actions"][:, rot]).as_matrix(),
            Rotation.from_rotvec(actions[:, rot]).as_matrix(),
            atol=4e-7,
        )
    for result in (delta, restored):
        np.testing.assert_array_equal(result["actions"][:, [6, 13]], actions[:, [6, 13]])
        np.testing.assert_array_equal(result["actions"][:, 14:], actions[:, 14:])
        np.testing.assert_array_equal(result["state"], state)
        assert result["actions"].dtype == actions.dtype
    np.testing.assert_array_equal(actions, original)


def test_rotation_across_pi_is_small():
    state = np.zeros(26)
    actions = np.zeros((1, 14))
    state[5] = np.deg2rad(179)
    actions[0, 5] = np.deg2rad(-179)
    delta = transforms.TCPRelativeActions()({"state": state, "actions": actions})
    np.testing.assert_allclose(delta["actions"][0, 3:6], [0, 0, np.deg2rad(2)], atol=1e-12)


def test_inference_input_without_actions():
    observation = {"state": np.zeros(26)}
    assert transforms.TCPRelativeActions()(observation) is observation


@pytest.mark.parametrize(("extra_delta", "so3"), [(False, False), (False, True), (True, False), (True, True)])
def test_config_switches_and_output_order(monkeypatch, tmp_path, extra_delta, so3):
    # Avoid downloading the tokenizer; only inspect robot-specific transforms.
    monkeypatch.setattr(config.ModelTransformFactory, "__call__", lambda *args: transforms.Group())
    data = config.LeRobotDualUR5eDataConfig(extra_delta_transform=extra_delta, use_so3_delta=so3).create(
        tmp_path, config.pi0_config.Pi0Config(pi05=True)
    )
    inputs = data.data_transforms.inputs
    outputs = data.data_transforms.outputs
    if not extra_delta:
        assert len(inputs) == len(outputs) == 1
    elif so3:
        assert isinstance(inputs[-1], transforms.TCPRelativeActions)
        assert not inputs[-1].inverse
        assert isinstance(outputs[0], transforms.TCPRelativeActions)
        assert outputs[0].inverse  # Restore absolute poses before DualUROutputs crops actions.
    else:
        assert isinstance(inputs[-1], transforms.DeltaActions)
        assert isinstance(outputs[0], transforms.AbsoluteActions)
