"""Windows client: persistent socket, SDK FK/IK only, no local solver fallback."""
import json
import os
import socket
import numpy as np


class SDKArmClient:
    def __init__(self, host="127.0.0.1", port=None, side="right", timeout=60.):
        self.side = side
        if port is None:
            port = int(os.environ.get("T701_SDK_PORT", "18701"))
        self.socket = socket.create_connection((host, port), timeout=timeout)
        self.stream = self.socket.makefile("rwb")
        self.metadata = self.request("hello")
        self.names = self.metadata["joint_names"]
        self.lower = np.asarray(self.metadata["lower"])
        self.upper = np.asarray(self.metadata["upper"])
        self.tcp_offset = np.asarray(self.metadata["tcp_offset"])
        self.statistics = {"fk_requests": 0, "ik_requests": 0, "SDK DLS": 0, "SDK QP": 0,
                           "server_elapsed_ms": 0.}

    def request(self, op, **fields):
        states=fields.get('states')
        if op=='mesh_collision' and states is not None and len(states)>128:
            rest={k:v for k,v in fields.items() if k!='states'}
            last=None
            for start in range(0,len(states),128):
                result=self.request(op,states=states[start:start+128],**rest)
                if not result['safe']:
                    return {**result,'samples':start+result.get('samples',1),
                            'first_unsafe_sample':start+result.get('first_unsafe_sample',0)}
                last=result
            return {**last,'samples':len(states)}
        request = {"op": op, "side": self.side, **fields}
        self.stream.write((json.dumps(request, allow_nan=False) + "\n").encode())
        self.stream.flush()
        line = self.stream.readline(1024 * 1024)
        if not line:
            raise ConnectionError("WSL SDK service closed the connection")
        response = json.loads(line)
        if not response["ok"]:
            raise RuntimeError(response["error"])
        if hasattr(self, "statistics"):
            self.statistics["server_elapsed_ms"] += response.get("elapsed_ms", 0.)
        return response["result"]

    def fk(self, q):
        result = self.request("fk", q=np.asarray(q, dtype=float).tolist())
        self.statistics["fk_requests"] += 1
        return np.asarray(result["transform"])

    def ik(self, position, rotation, seed=None, *, iterations=None, qp_iterations=None):
        budget = {}
        if iterations is not None:
            budget['max_iter'] = iterations
        if qp_iterations is not None:
            budget['qp_max_iter'] = qp_iterations
        result = self.request("ik", position=np.asarray(position).tolist(), rotation=np.asarray(rotation).tolist(),
                              seed=None if seed is None else np.asarray(seed).tolist(), **budget)
        self.statistics["ik_requests"] += 1
        self.statistics[result["algorithm"]] += 1
        return np.asarray(result["q"])

    def close(self):
        self.stream.close()
        self.socket.close()
