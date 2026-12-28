"""Windows host entry point. Keep the extra dependencies out of Kit and the user's venv."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT/"outputs/envs/dive"
CHECK = """import numpy, PIL, websockets.asyncio.server, websockets.sync.client
assert 14 <= int(websockets.__version__.split('.')[0]) < 17
"""


def ready(python):
    return subprocess.run([str(python), "-I", "-c", CHECK], capture_output=True).returncode == 0


def main():
    cli = sys.argv[1:]
    mode = "serve" if "--serve" in cli else "verify"
    if mode == "serve":
        cli.remove("--serve")
    if not ("-h" in cli or "--help" in cli):
        if not shutil.which("git"):
            raise SystemExit("Install Git for Windows first.")
        if mode == "verify" and (not shutil.which("node") or subprocess.run(
            ["node", "-e", "process.exit(typeof WebSocket === 'function' ? 0 : 1)"]
        ).returncode):
            raise SystemExit("Install Node.js 22.15+ with built-in WebSocket support first.")
    python = Path(sys.executable)
    if not ready(python):
        python = ENV/("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not python.exists():
            venv.create(ENV, with_pip=True)
        if not ready(python):
            subprocess.run([str(python), "-I", "-m", "pip", "install", "numpy>=1.26,<3",
                            "websockets>=14.2,<17", "Pillow>=10"], check=True)
    return subprocess.call([str(python), "-I", str(ROOT/"scripts/run_dive_isaac.py"),
                            mode, "--fetch-clients", *cli], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
