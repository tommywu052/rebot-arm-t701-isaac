"""Reproducible dual-arm trials; retain every outcome and every recorded clip."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.dual_plan import placements
from t701_pick.sdk_client import SDKArmClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--output", default=str(ROOT / "outputs/dual-random-sdk-601"))
    parser.add_argument("--isaac-root", default="C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64")
    args = parser.parse_args()
    if not 1 <= args.trials <= 10:
        raise ValueError("Use 1 to 10 trials")
    runtime, output = Path(args.isaac_root), Path(args.output).resolve()
    if not (runtime / "VERSION").read_text().startswith("6.0.1"):
        raise RuntimeError("Isaac Sim 6.0.1 required")
    client = SDKArmClient(timeout=180)
    metadata = client.metadata
    client.close()
    if "collision" not in metadata:
        raise RuntimeError("Restart the WSL SDK service to enable the collision API")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "seeds": [args.seed + i for i in range(args.trials)],
                "sampled_positions": [placements(args.seed + i) for i in range(args.trials)],
                "trials": [], "ik_backend": "t701_sdk_wsl", "collision_geometry": "per-link convex hulls from full gripper URDF"}
    summary = output / "summary.json"
    summary.write_text(json.dumps(manifest, indent=2))
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    clips = []
    for index, seed in enumerate(manifest["seeds"], 1):
        folder = output / f"trial-{index:02d}"
        folder.mkdir(exist_ok=True)
        command = [str(runtime / "python.bat"), "-s", str(ROOT / "scripts/run_dual_isaac.py"), "--headless",
                   "--seed", str(seed), "--trial-label", f"Pair {index}/{args.trials}", "--output", str(folder)]
        print(f"Starting dual pair {index}/{args.trials} seed {seed}", flush=True)
        with (folder / "isaac.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=360)
        result = json.loads((folder / "report.json").read_text())
        result.update(returncode=process.returncode, trial=index)
        if process.returncode != 0:
            result["status"] = "failed"
        manifest["trials"].append(result)
        summary.write_text(json.dumps(manifest, indent=2))
        movie = folder / "t701_dual_pick_place.mp4"
        if movie.exists() and movie.stat().st_size > 1024:
            clips.append(movie)
        print(f"Pair {index}: {result['status']}", flush=True)
    manifest["passed"] = sum(t["status"] == "passed" for t in manifest["trials"])
    manifest["total"] = args.trials
    manifest["status"] = "passed" if manifest["passed"] == args.trials else "failed"
    if clips:
        playlist = output / "clips.txt"
        playlist.write_text("".join(f"file '{p.relative_to(output).as_posix()}'\n" for p in clips), encoding="utf-8")
        movie = output / "t701_dual_random_pick_place.mp4"
        subprocess.run([shutil.which("ffmpeg"), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(playlist), "-c", "copy", "-movflags", "+faststart", str(movie)], check=True)
        manifest.update(video=str(movie), recorded_trials=len(clips))
    summary.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"passed": manifest["passed"], "total": args.trials, "video": manifest.get("video")}), flush=True)
    return 0 if manifest["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
