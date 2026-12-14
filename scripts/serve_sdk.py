"""Persistent newline-JSON FK/IK service. Run only in the WSL SDK venv."""
from pathlib import Path
import argparse
import json
import socketserver
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.sdk_offline import SDKOfflineArm
from t701_pick.collision import DualCollisionGuard
from t701_pick.mesh_validation import MeshValidator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18701)
    parser.add_argument("--sdk-root", default=str(ROOT / "external/reBot-Arm-T701-SDK-main"))
    args = parser.parse_args()
    arms = {side: SDKOfflineArm(Path(args.sdk_root), side) for side in ("right", "left")}
    collision = DualCollisionGuard(Path(args.sdk_root))
    mesh_validation=MeshValidator(Path(args.sdk_root))
    lock = threading.Lock()

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            while True:
                line = self.rfile.readline(1024 * 1024 + 1)
                if not line:
                    return
                if len(line) > 1024 * 1024:
                    return
                started = time.perf_counter()
                try:
                    request = json.loads(line)
                    with lock:
                        arm = arms[request.get("side", "right")]
                        op = request["op"]
                        if op == "hello":
                            result = {**arm.metadata, "statistics": dict(arm.statistics),
                                      'mesh_validation':True,
                                      "collision": {"geometry_count": len(collision.geometry.geometryObjects),
                                                    "active_robot_pairs": len(collision.geometry.collisionPairs),
                                                    "excluded_pairs": collision.excluded_pairs}}
                        elif op == "fk":
                            result = {"transform": arm.fk_tcp(request["q"]).tolist()}
                        elif op == "ik":
                            result = arm.solve(request["position"], request["rotation"], request.get("seed"),
                                               max_iter=request.get('max_iter',1000),
                                               qp_max_iter=request.get('qp_max_iter',1200))
                        elif op == "collision":
                            result = collision.path(request["states"], request.get("table"), request.get("objects", []), request.get("margin", .004))
                        elif op == 'mesh_collision':
                            result=mesh_validation.validate(request['states'],request.get('table'),request.get('objects',[]))
                        else:
                            raise ValueError("Unknown operation")
                    response = {"ok": True, "result": result, "elapsed_ms": (time.perf_counter() - started) * 1000}
                except Exception as exc:
                    response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                self.wfile.write((json.dumps(response, allow_nan=False) + "\n").encode())
                self.wfile.flush()

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with Server((args.host, args.port), Handler) as server:
        print(json.dumps({"status": "ready", "host": args.host, "port": args.port,
                          "right": arms["right"].metadata}), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
