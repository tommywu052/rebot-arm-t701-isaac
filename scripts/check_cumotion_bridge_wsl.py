from pathlib import Path
import json
import socket

root = Path(__file__).resolve().parents[1]
endpoint = json.loads((root/'outputs/cumotion-service/endpoint.json').read_text())
with socket.create_connection((endpoint['host'], endpoint['port']), timeout=3) as sock:
    stream = sock.makefile('rwb')
    stream.write(b'{"op":"hello"}\n')
    stream.flush()
    metadata = json.loads(stream.readline())
assert metadata['ok']
print(json.dumps({'status': 'passed', 'version': metadata['result']['version'], 'windows_standalone_reachable_from_wsl': True}))
