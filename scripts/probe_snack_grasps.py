from pathlib import Path
import json
import os
import sys
import argparse
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.sdk_client import SDKArmClient
from t701_pick.snack_plan import select_grasp
from t701_pick.task import TOOL_DOWN
parser = argparse.ArgumentParser()
parser.add_argument('--trial', type=Path, default=ROOT/'outputs/snack-sorting/trial-09')
parser.add_argument('--sdk-port', type=int, default=18712)
args = parser.parse_args()
os.environ['T701_SDK_PORT'] = str(args.sdk_port)
trial = args.trial
observation = np.load(trial/'capture/observation.npz')
poses = json.loads((trial/'pose/report.json').read_text())
candidates = json.loads((trial/'graspgenx/grasps.json').read_text())
for name in ('oreo', 'chips'):
    pose = observation['world_from_optical'] @ poses['objects'][name]['optical_from_object']
    side = 'left' if pose[1, 3] > 0 else 'right'
    arm = SDKArmClient(side=side, timeout=180.)
    try:
        initial = arm.ik([.24, .34 if side == 'left' else -.34, .2375], TOOL_DOWN)
        print(name, 'searching SDK-feasible model candidates', flush=True)
        tcp, stats = select_grasp(candidates['objects'][name], pose, arm=arm, initial_q=initial)
        print(json.dumps({'object': name, 'tcp': tcp.tolist(), 'stats': stats}), flush=True)
    finally:
        arm.close()
