"""Start/reuse the local WSL2 service; no visible shell window required."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.sdk_client import SDKArmClient


def health(port):
    client = SDKArmClient(port=port, timeout=2.)
    try:
        metadata = client.metadata
        if metadata["backend"] != "t701_sdk_wsl" or metadata["hardware_initialized"]:
            raise RuntimeError("Unexpected service on the SDK port")
        return metadata
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--distro", default="Ubuntu-22.04")
    parser.add_argument("--port", type=int, default=18701)
    args = parser.parse_args()
    try:
        metadata = health(args.port)
        print(json.dumps({"status": "already_running", "sdk": metadata}, indent=2))
        return
    except OSError:
        pass
    linux_root = subprocess.run(["wsl.exe", "-d", args.distro, "--", "wslpath", "-u", ROOT.as_posix()],
                                capture_output=True, text=True, check=True).stdout.strip()
    folder = ROOT / "outputs/wsl-sdk"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "service.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(["wsl.exe", "-d", args.distro, "--", "bash",
                                    linux_root + "/scripts/start_wsl_sdk.sh", "--port", str(args.port)],
                                   stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(60):
        if process.poll() is not None:
            raise RuntimeError("WSL SDK service exited; inspect outputs/wsl-sdk/service.log")
        try:
            metadata = health(args.port)
            (folder / "launcher_pid.txt").write_text(str(process.pid))
            print(json.dumps({"status": "started", "sdk": metadata}, indent=2))
            return
        except OSError:
            time.sleep(.5)
    raise TimeoutError("WSL SDK service did not become ready within 30 seconds")


if __name__ == "__main__":
    main()
