"""Five fresh same-seed MoveIt/native vs in-process/native physics trials."""
from pathlib import Path
import hashlib,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from t701_pick.obstacles import tabletop_obstacles


def main():
    output=ROOT/'outputs/moveit-vs-direct-cumotion-5-601'
    if output.exists():
        raise FileExistsError('Frozen comparison already exists')
    output.mkdir()
    files=['scripts/run_dual_isaac.py','scripts/run_moveit_trials.py','scripts/serve_cumotion.py',
        'scripts/serve_sdk.py','scripts/moveit_gateway.py','scripts/invoke_direct_trial.ps1',
        'scripts/invoke_moveit_trial.ps1','t701_pick/direct_cumotion.py','t701_pick/cumotion_core.py',
        't701_pick/cumotion_bounds.py','t701_pick/native_loader.py','t701_pick/mesh_validation.py',
        't701_pick/collision.py','t701_pick/dual_plan.py','t701_pick/moveit_client.py','t701_pick/obstacles.py',
        'ros2_ws/src/t701_cumotion_moveit/src/planner.cpp',
        'ros2_ws/src/t701_moveit_config/config/cumotion_optimizer.yaml',
        'ros2_ws/src/t701_moveit_config/config/planners.yaml',
        'outputs/assets/cumotion/t701.urdf','outputs/assets/cumotion/t701_open.xrdf','outputs/assets/cumotion/t701_held.xrdf']
    native='outputs/envs/cumotion/Lib/site-packages/cumotion/'
    files += [native+'cumotion.dll',native+'_cumotion.cp312-win_amd64.pyd']
    frozen={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    manifest={'started_unix':time.time(),'seeds':list(range(20261208,20261213)),
        'obstacle_count':3,'sha256':frozen,'status':'running','batches':[],
        'native_version':'1.1.0','same_native_factory':'t701_pick.cumotion_core.Planner',
        'primary_timing':'Complete phase planner call including scene/attachments, native planning, transport and mesh validation; SDK preflight reported separately in task wall time.',
        'common_policy':{'joint_corridor_rad':.02,'preflight_margin_m':.004,'runtime_margin_m':.002,
                         'lookahead_s':.10,'sampling_joint_step_rad':.003}}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (output/'scene_manifest.json').write_text(json.dumps([{'seed':s,'obstacles':tabletop_obstacles(s,3)} for s in manifest['seeds']],indent=2))
    for backend in ('moveit','direct'):
        print('Starting',backend,flush=True)
        with (output/(backend+'-batch.log')).open('w') as log:
            result=subprocess.run([sys.executable,str(ROOT/'scripts/run_moveit_trials.py'),'--backend',backend,
                '--pipeline','cumotion','--seed','20261208','--trials','5','--obstacle-count','3',
                '--output',str(output/backend)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
        manifest['batches'].append({'backend':backend,'returncode':result.returncode})
        (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
        print(backend,'completed',result.returncode,flush=True)
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in frozen.items())
    manifest.update(status='passed' if all(x['returncode']==0 for x in manifest['batches']) else 'failed',completed_unix=time.time())
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return 0 if manifest['status']=='passed' else 1


if __name__=='__main__':
    sys.exit(main())
