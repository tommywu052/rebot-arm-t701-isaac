"""Serve a fine-tuned T701 GR00T policy on loopback for the Windows Isaac runner."""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys

import numpy as np
import torch

from gr00t.policy.gr00t_policy import Gr00tPolicy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from t701_pick.gr00t_spec import GROUPS, HEAD_CAMERAS, HEIGHT, JOINT_NAMES, TASK, THREE_CAMERAS, WIDTH


def predict(policy, request, cameras):
    images = request.get("images")
    if images is None and cameras == HEAD_CAMERAS:
        images = {"head": request["rgb"]}
    if not isinstance(images, dict) or set(images) != set(cameras):
        raise ValueError("Invalid T701 camera observations")
    video = {}
    for camera in cameras:
        pixels = base64.b64decode(images[camera], validate=True)
        image = np.frombuffer(pixels, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3).copy()
        video[camera] = image[None, None]
    joints = np.asarray(request["state"], dtype=np.float32)
    if joints.shape != (len(JOINT_NAMES),) or not np.isfinite(joints).all() or request["task"] != TASK:
        raise ValueError("Invalid T701 observation")
    observation = {
        "video": video,
        "state": {key: joints[None, None, start:end] for key, (start, end) in GROUPS.items()},
        "language": {"annotation.human.task_description": [[TASK]]},
    }
    action, _ = policy.get_action(observation)
    return np.concatenate([action[key][0] for key in GROUPS], axis=-1).tolist()


def serve(checkpoint, port):
    checkpoint = checkpoint.resolve(strict=True)
    policy = Gr00tPolicy("NEW_EMBODIMENT", str(checkpoint), device="cuda:0")
    cameras = tuple(policy.modality_configs["video"].modality_keys)
    if cameras not in (HEAD_CAMERAS, THREE_CAMERAS):
        raise ValueError(f"Unsupported T701 camera layout: {cameras}")
    metadata = {"model": "GR00T-N1.7", "checkpoint": str(checkpoint), "embodiment": "NEW_EMBODIMENT"}
    if cameras != HEAD_CAMERAS:
        metadata["cameras"] = cameras

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload):
            body = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, metadata)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path not in ("/action", "/reset"):
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 400_000 * len(cameras):
                    raise ValueError("Unexpected request size")
                request = json.loads(self.rfile.read(size))
                if self.path == "/reset":
                    torch.manual_seed(int(request["seed"]))
                    policy.reset()
                    result = {"ready": True}
                else:
                    result = {"action": predict(policy, request, cameras)}
                self.reply(200, result)
            except (ValueError, KeyError, TypeError) as error:
                self.reply(400, {"error": str(error)})

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Serving {checkpoint} on 127.0.0.1:{port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", type=int, default=18707)
    args = parser.parse_args()
    serve(args.checkpoint, args.port)
