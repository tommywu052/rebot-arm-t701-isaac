"""Start/reuse WSL MoveIt and skill services in a hidden process."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.moveit_client import MoveItClient


def health():
    client = MoveItClient(timeout=2)
    try:
        return client.metadata
    finally:
        client.close()


def main():
    try:
        print(json.dumps(health(), indent=2))
        return
    except (OSError, RuntimeError):
        pass
    folder = ROOT / 'outputs/moveit-service'
    folder.mkdir(parents=True, exist_ok=True)
    linux = subprocess.check_output(['wsl.exe', '-d', 'Ubuntu-22.04', '--', 'wslpath', '-u', ROOT.as_posix()], text=True).strip()
    with (folder / 'gateway.log').open('a', encoding='utf-8') as log:
        process = subprocess.Popen(['wsl.exe', '-d', 'Ubuntu-22.04', '--', 'bash', linux + '/scripts/start_moveit_wsl.sh'],
            stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    for _ in range(180):
        if process.poll() is not None:
            raise RuntimeError('MoveIt service exited; inspect outputs/moveit-service/gateway.log')
        try:
            metadata = health()
            (folder / 'launcher_pid.txt').write_text(str(process.pid))
            print(json.dumps(metadata, indent=2))
            return
        except (OSError, RuntimeError):
            time.sleep(.5)
    raise TimeoutError('MoveIt did not become ready')


if __name__ == '__main__':
    main()
