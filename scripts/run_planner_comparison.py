"""Frozen same-seed batches. Never drop failed outcomes or overwrite prior runs."""
from pathlib import Path
import argparse
import json
import hashlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='outputs/ompl-cumotion-comparison-601')
    parser.add_argument('--trials',type=int,default=3)
    parser.add_argument('--seed',type=int,default=20261208)
    parser.add_argument('--obstacle-count',type=int,default=0)
    args = parser.parse_args()
    output = (ROOT/args.output).resolve()
    output.relative_to(ROOT/'outputs')
    if output.exists():
        raise FileExistsError('Use a fresh comparison directory')
    output.mkdir(parents=True)
    manifest = {'seeds':list(range(args.seed,args.seed+args.trials)), 'batches': [], 'status': 'running',
                'obstacle_count':args.obstacle_count,
                'cuMotion': {'version': '1.1.0', 'distribution': 'standalone Windows / CUDA 13.0',
                             'adapter': 't701_cumotion_moveit/StandalonePlanner'}}
    config = ROOT/'ros2_ws/src/t701_moveit_config/config/planners.yaml'
    manifest['planner_config_sha256'] = hashlib.sha256(config.read_bytes()).hexdigest()
    (output/'planners.yaml').write_bytes(config.read_bytes())
    optimizer_config=ROOT/'ros2_ws/src/t701_moveit_config/config/cumotion_optimizer.yaml'
    manifest['optimizer_config_sha256']=hashlib.sha256(optimizer_config.read_bytes()).hexdigest()
    (output/'cumotion_optimizer.yaml').write_bytes(optimizer_config.read_bytes())
    manifest['common_policy'] = {'joint_corridor_slack_rad': .02, 'sdk_planning_clearance_m': .004,
                                'runtime_clearance_m': .002, 'lookahead_s': .1,
                                'joint_state_publish_rate_hz': 100.,
                                'task_phase_timing': 'same for both; native optimizer timing is not executed'}
    for pipeline in ['ompl','cumotion']:
        print('Starting full skill batch:', pipeline, flush=True)
        with (output/f'{pipeline}-batch.log').open('w') as log:
            process = subprocess.run([sys.executable, str(ROOT/'scripts/run_moveit_trials.py'), '--pipeline', pipeline,
                '--trials',str(args.trials),'--seed',str(args.seed),'--obstacle-count',str(args.obstacle_count),'--output',str(output/pipeline)], cwd=ROOT,
                stdout=log, stderr=subprocess.STDOUT, timeout=max(2100,700*args.trials))
        manifest['batches'].append({'pipeline':pipeline,'returncode':process.returncode})
        (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
        print(pipeline,'completed',process.returncode,flush=True)
    manifest['status']='passed' if all(p['returncode']==0 for p in manifest['batches']) else 'failed'
    assert hashlib.sha256(config.read_bytes()).hexdigest() == manifest['planner_config_sha256']
    assert hashlib.sha256(optimizer_config.read_bytes()).hexdigest() == manifest['optimizer_config_sha256']
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return 0 if manifest['status']=='passed' else 1


if __name__=='__main__':
    sys.exit(main())
