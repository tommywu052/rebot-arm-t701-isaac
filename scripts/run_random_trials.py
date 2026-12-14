"""Run every seeded scene in Isaac 6.0.1 and concatenate all recorded trials."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.randomization import sample_positions, LOWER_XY, UPPER_XY


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--isaac-root", default="C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64")
    parser.add_argument("--output", default=str(ROOT / "outputs/random-sdk-601"))
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--sdk-host", default="127.0.0.1")
    parser.add_argument("--sdk-port", type=int, default=18701)
    args = parser.parse_args()
    runtime = Path(args.isaac_root)
    if not (runtime / "VERSION").read_text().startswith("6.0.1"):
        raise RuntimeError("Isaac Sim 6.0.1 is required")
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("FFmpeg is required")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    positions = sample_positions(args.trials, args.seed)
    from t701_pick.sdk_client import SDKArmClient
    client = SDKArmClient(args.sdk_host, args.sdk_port)
    sdk_metadata = client.metadata
    client.close()
    manifest = {"seed": args.seed, "bounds_xy_m": [LOWER_XY.tolist(), UPPER_XY.tolist()],
                "min_separation_m": .035, "positions_xy_m": [p.tolist() for p in positions],
                "ik_backend": "t701_sdk_wsl", "sdk_metadata": sdk_metadata, "trials": []}
    manifest_path = output / "summary.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    clips = []
    for index, point in enumerate(positions, 1):
        trial = output / f"trial-{index:02d}"
        trial.mkdir(exist_ok=True)
        command = [str(runtime / "python.bat"), "-s", str(ROOT / "scripts/run_isaac.py"),
                   "--headless", "--record-video", "--output", str(trial),
                   "--spawn-xy", *[str(value) for value in point], "--lift-height", ".10",
                   "--trial-label", f"Trial {index}/{args.trials}",
                   "--sdk-host", args.sdk_host, "--sdk-port", str(args.sdk_port)]
        print(f"Starting trial {index}/{args.trials}: {point.tolist()}", flush=True)
        with (trial / "isaac.log").open("w", encoding="utf-8") as log:
            try:
                result = subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=300)
                returncode = result.returncode
            except subprocess.TimeoutExpired:
                returncode = -1
        report_path = trial / "report.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else {"status": "failed", "error": "No report"}
        report.update(trial_index=index, spawn_xy_m=point.tolist(), returncode=returncode)
        if returncode != 0 or report.get("status") != "passed":
            report["status"] = "failed"
        clip = trial / "t701_pick_place.mp4"
        if clip.exists() and clip.stat().st_size > 1024:
            clips.append(clip)
        manifest["trials"].append(report)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Trial {index}: {report['status']}", flush=True)
    passed = sum(report["status"] == "passed" for report in manifest["trials"])
    manifest.update(passed=passed, total=args.trials, status="passed" if passed == args.trials else "failed")
    if clips:
        # Relative generated file names avoid FFmpeg concat escaping of workspace paths.
        playlist = output / "clips.txt"
        playlist.write_text("".join(f"file '{clip.relative_to(output).as_posix()}'\n" for clip in clips), encoding="utf-8")
        movie = output / "t701_random_pick_place.mp4"
        subprocess.run([executable, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(playlist), "-c", "copy", "-movflags", "+faststart", str(movie)], check=True)
        manifest["video"] = str(movie)
        manifest["recorded_trials"] = len(clips)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "total": args.trials, "video": manifest.get("video")}), flush=True)
    return 0 if passed == args.trials else 1


if __name__ == "__main__":
    sys.exit(main())
