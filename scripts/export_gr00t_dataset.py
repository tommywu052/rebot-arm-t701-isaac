"""Validate completed Isaac episodes and export GR00T LeRobot v2.1 data."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t701_pick.gr00t_spec import (EVAL_SEED, FPS, GROUPS, HEAD_CAMERAS, HEIGHT, JOINT_NAMES, SNACK_TASK, TASK,
                                THREE_CAMERAS, WIDTH)

DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def feature(dtype, shape=(1,), names=None):
    return {"dtype": dtype, "shape": list(shape), "names": names}


def load_episode(folder, frames, cameras):
    with np.load(folder / "trajectory.npz", allow_pickle=False) as arrays:
        state, action = arrays["state"], arrays["action"]
        if arrays["joint_names"].tolist() != JOINT_NAMES or int(arrays["fps"]) != FPS:
            raise ValueError(f"Joint layout or frame rate mismatch in {folder}")
    for values in (state, action):
        if values.shape != (frames, len(JOINT_NAMES)) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Invalid state or action data in {folder}")
    videos = {camera: folder / f"{camera}.mp4" for camera in cameras}
    for path in videos.values():
        probe = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(path)]))
        stream, = probe["streams"]
        if (stream["codec_name"], stream["width"], stream["height"], stream["pix_fmt"]) != ("h264", WIDTH, HEIGHT, "yuv420p"):
            raise ValueError(f"Unexpected video format in {path}")
        if int(stream["nb_frames"]) != frames or Fraction(stream["avg_frame_rate"]) != FPS:
            raise ValueError(f"Video and trajectory length/rate mismatch in {path}")
    return videos, state, action


def export(collection, dataset, expected, *, additional=(), use_committed=False):
    successful = []
    layouts, tasks = set(), set()
    for source in (collection, *additional):
        summary = json.loads((source / "collection.json").read_text(encoding="utf-8"))
        allowed_states = ("running", "passed") if use_committed else ("passed",)
        if (summary["mode"] not in ("collect", "dagger", "replay") or summary["fps"] != FPS
                or summary["task"] not in (TASK, SNACK_TASK)):
            raise ValueError(f"Collection uses a different task or sampling rate: {source}")
        if summary["status"] not in allowed_states:
            raise ValueError(f"Collection status is {summary['status']}: {source}")
        layouts.add(tuple(summary.get("cameras", HEAD_CAMERAS)))
        tasks.add(summary["task"])
        successful.extend((source, entry) for entry in summary["episodes"] if entry["passed"])
    if len(layouts) != 1 or not layouts.issubset({HEAD_CAMERAS, THREE_CAMERAS}):
        raise ValueError("All training episodes must have the same supported camera layout")
    if len(tasks) != 1:
        raise ValueError("All exported training episodes must have the same task")
    task = tasks.pop()
    cameras = layouts.pop()
    camera_keys = {camera: f"observation.images.{camera}" for camera in cameras}
    seeds = [entry["seed"] for _, entry in successful]
    if len(set(seeds)) != len(seeds) or any(seed >= EVAL_SEED for seed in seeds):
        raise ValueError("Invalid training seed set")
    if len(seeds) < expected or (len(seeds) != expected and not use_committed):
        raise ValueError(f"Expected {expected} successful demonstrations, found {len(seeds)}")
    successful = successful[:expected]
    seeds = seeds[:expected]
    if dataset.exists():
        raise FileExistsError(dataset)
    dataset.parent.mkdir(parents=True, exist_ok=True)
    episodes = []
    offset = 0
    with TemporaryDirectory(prefix=".t701-export-", dir=dataset.parent) as temporary:
        root = Path(temporary) / "dataset"
        meta = root / "meta"
        meta.mkdir(parents=True)
        for index, (source, entry) in enumerate(successful):
            frames = entry["frames"]
            folder = source / f"seed-{entry['seed']:010d}"
            committed = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            if committed != entry:
                raise ValueError(f"Episode was not committed by the collector: {folder}")
            if tuple(entry.get("cameras", HEAD_CAMERAS)) != cameras:
                raise ValueError(f"Episode camera layout disagrees with collection: {folder}")
            videos, state, action = load_episode(folder, frames, cameras)
            if entry["mode"] == "dagger":
                takeover = entry.get("takeover", {})
                if (takeover.get("policy_frames", 0) <= 0 or entry.get("cuMotion_calls", 0) <= 0
                        or not np.array_equal(state[0], np.asarray(takeover.get("state"), dtype=np.float32))):
                    raise ValueError(f"Correction must start at the recorded intervention state: {folder}")
            keys = {"episode_chunk": index // 1000, "episode_index": index}
            for camera, video in videos.items():
                encoded = root / VIDEO_PATH.format(**keys, video_key=camera_keys[camera])
                encoded.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(video, encoded)
            parquet = root / DATA_PATH.format(**keys)
            parquet.parent.mkdir(parents=True, exist_ok=True)
            frame_index = np.arange(frames, dtype=np.int64)
            vector_type = pa.list_(pa.float32())
            pq.write_table(pa.table({
                "observation.state": pa.array(state.tolist(), type=vector_type),
                "action": pa.array(action.tolist(), type=vector_type),
                "timestamp": pa.array(frame_index / FPS, type=pa.float32()),
                "frame_index": frame_index,
                "episode_index": np.full(frames, index, dtype=np.int64),
                "index": frame_index + offset,
                "task_index": np.zeros(frames, dtype=np.int64),
                "annotation.human.task_description": np.zeros(frames, dtype=np.int64),
                "next.done": frame_index == frames - 1,
            }), parquet)
            episodes.append({"episode_index": index, "length": frames, "tasks": [task]})
            offset += frames

        fields = {key: {"start": first, "end": end} for key, (first, end) in GROUPS.items()}
        modality = {"state": fields, "action": fields, "video": {key: {"original_key": value} for key, value in camera_keys.items()},
                    "annotation": {"human.task_description": {"original_key": "annotation.human.task_description"}}}
        vector = feature("float32", (len(JOINT_NAMES),), JOINT_NAMES)
        features = {"observation.state": vector, "action": vector, "timestamp": feature("float32"),
                    "next.done": feature("bool")}
        features.update({name: feature("int64") for name in ("frame_index", "episode_index", "index", "task_index",
                                                              "annotation.human.task_description")})
        video_feature = feature("video", (HEIGHT, WIDTH, 3), ["height", "width", "channels"]) | {
            "info": {"video.height": HEIGHT, "video.width": WIDTH, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "video.fps": FPS, "video.channels": 3, "has_audio": False}}
        features.update(dict.fromkeys(camera_keys.values(), video_feature))
        info = {"codebase_version": "v2.1", "robot_type": "rebot_arm_t701", "total_episodes": expected,
                "total_frames": offset, "total_tasks": 1, "total_videos": expected * len(cameras),
                "total_chunks": (expected + 999) // 1000, "chunks_size": 1000, "fps": FPS,
                "splits": {"train": f"0:{expected}"}, "data_path": DATA_PATH, "video_path": VIDEO_PATH,
                "features": features}
        for name, content in (("info", info), ("modality", modality), ("t701_seeds", seeds)):
            (meta / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        if task == SNACK_TASK or additional or any(entry["mode"] == "replay" for _, entry in successful):
            sources = [{"seed": entry["seed"], "source": str(source), "mode": entry["mode"],
                        **({key: entry[key] for key in ("scene", "clutter", "carton_size_m", "spawn_m", "targets_m")}
                           if task == SNACK_TASK else {}),
                        **({"policy": entry["policy"], "takeover": entry["takeover"]}
                           if entry["mode"] == "dagger" else {}),
                        **({"replay": entry["replay"]} if entry["mode"] == "replay" else {})}
                       for source, entry in successful]
            (meta / "t701_collection_sources.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
        for name, rows in (("episodes", episodes), ("tasks", [{"task_index": 0, "task": task}])):
            (meta / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        root.rename(dataset)
    print(f"{dataset}: {expected} episodes, {offset} validated frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("collection", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--expected-episodes", type=int, default=100)
    parser.add_argument("--additional-collection", type=Path, action="append", default=[])
    parser.add_argument("--use-committed", action="store_true",
                        help="Export only committed episodes, even if a collector is still running")
    args = parser.parse_args()
    export(args.collection, args.dataset, args.expected_episodes,
           additional=args.additional_collection, use_committed=args.use_committed)
