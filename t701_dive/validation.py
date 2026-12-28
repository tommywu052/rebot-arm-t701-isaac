"""Only accept a complete, newly executed Isaac trial. Never infer success from a process exit."""
import json
import math
import numpy as np

from .isaac_task import PHASES, TARGETS, read_json
from .model import FRAME, SIDES, require, transform, vector, bounded
from .providers import foundation_pose


def evaluate(folder, source, seed, yaw):
    report = read_json(folder/"sorting_report.json")
    require(report.get("status") == "passed", report.get("error") or "Isaac evaluation did not pass")
    info = report["dive"]
    require(info["source"] == source and info["job_id"] == folder.name
            and report["seed"] == seed and report["yaw_degrees"] == list(yaw), "trial identity mismatch")
    require(info["simulation_only"] is True and info["hardware_initialized"] is False
            and info["offline_sdk_verified"] is True, "wrong SDK mode")
    require(info["stage"] == "evaluated" and tuple(info["phases"]) == PHASES
            and info["commands"] >= len(PHASES), "incomplete execution")
    poses = read_json(folder/"pose/report.json")
    scene = read_json(folder/"dive_scene.json")
    require(poses["backend"] == info["pose_backend"] == "NVlabs/FoundationPose"
            and poses["status"] == "pose_candidates" and scene["capture_id"] == folder.name
            and set(poses["objects"]) == set(scene["objects"]) == set(report["objects"]) == set(TARGETS),
            "missing FoundationPose evidence")
    with np.load(folder/"capture/observation.npz", allow_pickle=False) as obs:
        reconstructed = foundation_pose(poses, obs["world_from_optical"], np.eye(4),
            capture_id=folder.name, calibration_id="isaac-virtual-d435i")
    require(scene["frame"] == reconstructed["frame"] and
            scene["calibration_id"] == reconstructed["calibration_id"], "bad scene calibration")
    with np.load(folder/"joint_targets.npz", allow_pickle=False) as targets:
        trace = targets["trace"]
        require(trace.ndim == 2 and trace.shape == (info["commands"],19)
                and np.isfinite(trace).all(), "incomplete joint target trace")
    require(info["planner"] == "cumotion_direct_in_process" and info["native_version"] == "1.1.0",
            "expected native cuMotion 1.1.0")
    plans = read_json(folder/"direct_plans.json")
    require(tuple(p["phase"] for p in plans) == PHASES and
            all(p["pipeline"] == "cumotion" and p["success"] is True and p["mesh_samples"] > 0
                and all(c["error_code"] == 1 for c in p["plans"]) for p in plans),
            "incomplete trajectory or mesh validation")
    calls = sum(len(p["plans"]) for p in plans)
    require(calls == report["planning"]["native_calls"] == report["planning"]["successful_native_calls"]
            and calls > 0, "no successful native planning")
    require(all(p["plans"] for p in plans if p["phase"] in ("approach","transfer","retreat")),
            "missing free-space solver evidence")
    with (folder/"cumotion_native_calls.jsonl").open(encoding="utf8") as stream:
        native = [json.loads(line) for line in stream]
    require(len(native) == calls and all(n["success"] is True and n["joint_corridor_checked"] is True
            for n in native), "native log missing or inconsistent")
    requests = [(p["phase"], c["native"]) for p in plans for c in p["plans"]]
    for logged, (phase, request) in zip(native, requests):
        require(logged["id"].startswith(phase+":") and
                all(request[k] == v for k, v in logged.items()), "cuMotion phase or result mismatch")
    seen = []
    last = -1.
    samples = 0
    with (folder/"observations.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            samples += 1
            s = row["state"]
            require(math.isfinite(row["sim_s"]) and row["sim_s"] > last and s["seq"] == samples and
                    s["frame"] == FRAME and s["source"] == "isaac", "invalid simulation samples")
            last = row["sim_s"]
            for side in SIDES:
                bounded(side, s["arms"][side]["q_rad"])
                vector(s["arms"][side]["dq_rad_s"])
            if not seen or seen[-1] != row["phase"]:
                seen.append(row["phase"])
    require(samples == report["runtime_mesh_checks"] and tuple(seen) == PHASES, "missing runtime guards")
    metrics = {}
    for name, side in TARGETS.items():
        item = report["objects"][name]
        require(item["arm"] == item["target_plate"] == side, "wrong arm or plate")
        np.testing.assert_allclose(transform(reconstructed["objects"][name]["base_from_object"]),
                                   transform(scene["objects"][name]["base_from_object"]), atol=1e-6, rtol=0)
        np.testing.assert_allclose(transform(scene["objects"][name]["base_from_object"]),
                                   transform(item["world_from_object"]), atol=1e-6, rtol=0)
        points = report["wrist_pregrasp_observations"][side]["points_on_expected_object"]
        lift_z = info["lift_z_m"][side]
        require(points >= 25 and math.isfinite(lift_z) and lift_z > .176 and item["lifted"] is True,
                "wrist or physical lift failed")
        pos, target = [np.asarray(vector(item[k],3)) for k in ("final_position_m","target_position_m")]
        expected = [.30, .36 if side == "left" else -.36]
        require(np.allclose(target[:2], expected, atol=1e-6), "incorrect destination")
        xy, dz = float(np.linalg.norm(pos[:2]-target[:2])), abs(float(pos[2]-target[2]))
        require(item["placed"] is True and item["inside_plate"] is True and xy < .035 and dz < .012
                and abs(xy - item["placement_error_m"]) < 1e-6, "placement failed")
        metrics[name] = dict(arm=side, points=points, lift_z_m=lift_z, xy_mm=1000*xy, z_mm=1000*dz)
    with (folder/"t701_snack_sorting.mp4").open("rb") as video:
        require(video.read(12)[4:8] == b"ftyp", "missing MP4 header")
    return dict(placed=2, native_calls=calls, runtime_mesh_checks=samples, objects=metrics)
