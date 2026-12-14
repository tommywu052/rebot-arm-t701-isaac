from pathlib import Path
import json
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def health(host):
    with socket.create_connection((host, 18704), timeout=2) as sock:
        stream = sock.makefile('rwb')
        stream.write(b'{"op":"hello"}\n')
        stream.flush()
        result = json.loads(stream.readline())
        if not result['ok']:
            raise RuntimeError(result['error'])
        return result['result']


def main():
    route = subprocess.check_output(['wsl.exe', '-d', 'Ubuntu-22.04', '--', 'ip', '-4', 'route', 'show', 'default'], text=True)
    host = route.split()[2]
    folder = ROOT / 'outputs/cumotion-service'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'endpoint.json').write_text(json.dumps({'host': host, 'port': 18704}))
    try:
        print(json.dumps(health(host), indent=2))
        return
    except OSError:
        pass
    with (folder/'service.log').open('a') as log:
        process = subprocess.Popen([str(ROOT/'outputs/envs/cumotion/Scripts/python.exe'), '-u',
            str(ROOT/'scripts/serve_cumotion.py'), '--host', host], stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    for _ in range(60):
        if process.poll() is not None:
            raise RuntimeError('cuMotion exited; inspect outputs/cumotion-service/service.log')
        try:
            metadata = health(host)
            (folder/'pid.txt').write_text(str(process.pid))
            (folder/'health.json').write_text(json.dumps(metadata, indent=2))
            print(json.dumps(metadata, indent=2))
            return
        except OSError:
            time.sleep(.5)
    raise TimeoutError('cuMotion did not become ready')


if __name__ == '__main__':
    main()
