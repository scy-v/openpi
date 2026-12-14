"""Export PIKA LeRobot v2.1 poses in each wrist's first TCP frame (xyz RPY, radians).

Run from the OpenPI root: .venv/bin/python data/convert_pika.py data/raw_data/pika-20261213-195049
Action rows remain next-frame targets. Training computes current-TCP deltas later.
"""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from openpi.transforms import TCPEulerRelativeActions


def convert_episode(table: pa.Table, episode: int, stats: dict) -> pa.Table:
    if not len(table) or not np.all(table["episode_index"].to_numpy() == episode):
        raise ValueError(f"Invalid episode {episode}")
    if not np.array_equal(table["frame_index"].to_numpy(), np.arange(len(table))):
        raise ValueError(f"Unexpected frame order in episode {episode}")

    # Always take both references from the original observation, never action[0].
    initial = np.asarray(table["observation.state"][0].as_py(), dtype=np.float32)
    relative = TCPEulerRelativeActions()
    for key in ("observation.state", "action"):
        values = np.asarray(table[key].to_pylist(), dtype=np.float32)
        if values.shape != (len(table), 14) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key} in episode {episode}")
        poses = relative({"state": initial, "actions": values})["actions"]
        if key == "observation.state":
            # Eliminate numerical roundoff in the identity pose, retaining both grippers.
            poses[0].reshape(2, 7)[:, :6] = 0
        field = table.schema.field(key)
        table = table.set_column(table.schema.get_field_index(key), field, pa.array(poses.tolist(), type=field.type))
        stats[key] = {
            "min": poses.min(axis=0).tolist(),
            "max": poses.max(axis=0).tolist(),
            "mean": poses.mean(axis=0, dtype=np.float64).tolist(),
            "std": poses.std(axis=0, dtype=np.float64).tolist(),
            "count": [len(poses)],
        }
    return table


def export(source: Path, output: Path) -> None:
    if output.exists() or output.is_relative_to(source):
        raise ValueError(f"Choose a new output directory outside {source}: {output}")
    info = json.loads((source / "meta/info.json").read_text())
    if info["codebase_version"] != "v2.1":
        raise ValueError("Expected LeRobot v2.1")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / output.name
        shutil.copytree(source / "meta", dest / "meta")
        stats_path = Path("meta/episodes_stats.jsonl")
        seen = set()
        frames = 0
        with (source / stats_path).open() as src, (dest / stats_path).open("w") as out:
            for line in src:
                entry = json.loads(line)
                episode = entry["episode_index"]
                if episode in seen:
                    raise ValueError(f"Duplicate episode {episode}")
                seen.add(episode)
                path = info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode)
                table = convert_episode(pq.read_table(source / path), episode, entry["stats"])
                frames += len(table)
                (dest / path).parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(table, dest / path)
                out.write(json.dumps(entry, allow_nan=False) + "\n")
        if len(seen) != info["total_episodes"] or frames != info["total_frames"]:
            raise ValueError("Episode or frame count differs from meta/info.json")
        shutil.copytree(source / "videos", dest / "videos")
        dest.rename(output)
    print(f"Exported {len(seen)} episodes, {frames} frames to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source_dir = args.source.resolve()
    output_dir = source_dir.parent
    if output_dir.name == "raw_data":
        output_dir = output_dir.parent / "firstframe_data"
    export(source_dir, args.output.resolve() if args.output else output_dir / (source_dir.name + "-first-frame"))
