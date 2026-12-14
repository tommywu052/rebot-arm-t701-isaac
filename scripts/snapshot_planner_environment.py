from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from t701_pick.sdk_client import SDKArmClient
from t701_pick.moveit_client import MoveItClient


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    sdk=SDKArmClient()
    moveit=MoveItClient()
    files=['scripts/serve_cumotion.py','scripts/moveit_gateway.py','scripts/run_dual_isaac.py',
        't701_pick/dual_plan.py','t701_pick/moveit_client.py','t701_pick/cumotion_bounds.py','t701_pick/obstacles.py',
        'scripts/invoke_moveit_trial.ps1','ros2_ws/src/t701_interfaces/action/DualPickPlace.action',
        'ros2_ws/src/t701_cumotion_moveit/src/planner.cpp',
        'ros2_ws/src/t701_moveit_config/config/planners.yaml',
        'ros2_ws/src/t701_moveit_config/config/cumotion_optimizer.yaml',
        'outputs/assets/cumotion/t701.urdf','outputs/assets/cumotion/t701_open.xrdf',
        'outputs/assets/cumotion/t701_held.xrdf']
    result={'snapshot_unix_time':time.time(),'sdk':sdk.metadata,'moveit':moveit.metadata,
        'cumotion':json.loads((ROOT/'outputs/cumotion-service/health.json').read_text()),
        'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip(),
        'sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}}
    sdk.close()
    moveit.close()
    args.output.write_text(json.dumps(result,indent=2))
    print('Snapshot saved:',args.output)


if __name__=='__main__':
    main()
