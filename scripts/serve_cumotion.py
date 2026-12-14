"""Independent Windows cuMotion GPU service. No ROS imports or motor access."""
from pathlib import Path
import argparse
import json
import socketserver
import threading
import time
import sys
import numpy as np
import yaml
import cumotion as c

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'outputs/assets/cumotion'
sys.path.insert(0,str(ROOT))
from t701_pick.cumotion_bounds import constrained_optimizer


from t701_pick.cumotion_core import Planner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', required=True)
    parser.add_argument('--port', type=int, default=18704)
    args = parser.parse_args()
    planner = Planner()
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                try:
                    response = {'ok': True, 'result': planner.request(json.loads(line))}
                except Exception as error:
                    print('cuMotion error:', str(error), flush=True)
                    response = {'ok': False, 'error': str(error)}
                self.wfile.write((json.dumps(response, allow_nan=False)+'\n').encode())
                self.wfile.flush()
    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True
    with Server((args.host, args.port), Handler) as server:
        print('Independent cuMotion ready', args.host, args.port, flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
