"""Actual NVIDIA native planning dry-run from recorded model observations.

No simulation commands and no hardware. This is not a physical success result.
"""
from pathlib import Path
import argparse,json,sys,traceback,os
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ['T701_SDK_PORT']='18712'
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
p.add_argument('--source',type=Path,default=ROOT/'outputs/multi-object-sorting/attempt-02')
p.add_argument('--proposed-layout',action='store_true',help='Geometry design only: rigidly transport recorded model estimates')
p.add_argument('--map',type=Path,help='Alternative measured nvblox map for a design dry-run')
p.add_argument('--focus',help='Design test of one object, assuming all preceding objects are already at planned tray slots')
p.add_argument('--translate',action='append',nargs=4,metavar=('NAME','DX','DY','DZ'),default=[],help='Design-only rigid translation of model pose and candidates');a=p.parse_args()
a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
sys.stdout=(a.output/'preflight.log').open('w',buffering=1);sys.stderr=sys.stdout
from t701_pick.direct_cumotion import DirectCuMotion
from t701_pick.stack_plan import StackMotion
from t701_pick.multi_grasp_selection import select_for_tray
probe=(ROOT/'scripts/probe_multi_model_grasps.py').read_text().split('rows=[]')[0]
probe=probe.replace("folder=ROOT/'outputs/multi-object-sorting/attempt-02'",'folder=Path('+repr(str(a.source.resolve()))+')')
exec(probe)
if a.proposed_layout:
    from scipy.spatial.transform import Rotation
    changes={}
    for category,sign in [('oreo',1),('chips',-1)]:changes[category+'_01']=(.275,sign*.10,0.)
    for category,sign in [('yellow',1),('green',-1)]:
        changes[category+'_01']=(.32,sign*.05,-sign*18.)
        changes[category+'_02']=(.30,sign*.28,0.)
    changes.update(red_01=(.49,.12,0.),blue_01=(.49,-.12,0.))
    for name,(x,y,rotation) in changes.items():
        old=poses[name].copy();new=old.copy();new[:3,:3]=Rotation.from_euler('z',rotation,degrees=True).as_matrix()@old[:3,:3]
        new[:2,3]=[x,y];delta=new@np.linalg.inv(old);poses[name]=new
        candidates[name]['world_from_tcp']=(delta@np.asarray(candidates[name]['world_from_tcp'])).tolist()
for name,dx,dy,dz in a.translate:
    delta=np.eye(4);delta[:3,3]=[float(dx),float(dy),float(dz)]
    poses[name]=delta@poses[name]
    candidates[name]['world_from_tcp']=(delta@np.asarray(candidates[name]['world_from_tcp'])).tolist()
map_folder=a.map if a.map else a.source/'nvblox'
esdf_path=map_folder/'esdf.npz'
if (map_folder/'mesh_guard_obstacles.json').exists():
    mapped=json.loads((map_folder/'mesh_guard_obstacles.json').read_text())
    for obj in mapped:obj['native_exclude']=False
    obstacles+=mapped
planner=DirectCuMotion(a.output,table=SNACK_TABLE,payload_size=(.09,.05,.035),single_payloads=True,world_grippers=True,world_wrists=True,
                      free_space_phases=('pick_approach','sort_transfer','sort_retreat','park'),esdf_path=esdf_path if esdf_path.exists() else None)
motion=StackMotion(arms,planner,q,dict.fromkeys(arms,.075),poses,owners,SNACK_TABLE,sizes=sizes,obstacles=obstacles,
                   release_gap=.042,open_after_park=True,pregrasp_opening=.05,stationary_static=True)
motion.diagnostic=True;report={'status':'running','dry_run_only':True,'source_observations':str(a.source.resolve()),
    'planner':planner.metadata,'model_candidates_rigidly_transported_for_layout_design':a.proposed_layout or bool(a.translate),
    'design_translations':a.translate,
    'focus':a.focus,'assumed_placed_prefix':{},'objects':{}};counts=dict.fromkeys(trays,0)
try:
 if a.focus and (a.focus not in poses or data[a.focus]['category'] not in trays):
    raise ValueError('Focus must identify a sortable object in these model observations')
 def rank(name):
    carton=data[name]['category'] in ('oreo','chips');number=int(name.rsplit('_',1)[1])
    return (0 if carton and number==1 else 1 if not carton and number==1 else number if carton else 4,name)
 for name in sorted((n for n in poses if data[n]['category'] in trays),key=rank):
    category=data[name]['category'];print('PREFLIGHT '+name,flush=True)
    if a.focus and name!=a.focus:
        from t701_pick.stack_plan import flat_object_pose
        from t701_pick.multi_grasp_selection import flat_cube_pose
        tray=trays[category];size=sizes[name];carton=max(size)>.06
        poses[name]=(flat_object_pose if carton else flat_cube_pose)(poses[name],tray['slots'][counts[category]],.104+size[2]/2+.002,tray['yaw'] if carton else 0.)
        report['assumed_placed_prefix'][name]=poses[name].tolist();counts[category]+=1
        continue
    grasp,selection,target=select_for_tray(candidates[name],name,motion,trays[category],counts[category])
    for seg in motion.pending_segments:
        motion.q={s:seg.paths[s][-1].copy() for s in arms};motion.gaps=dict(seg.end_gaps)
    poses[name]=target.copy();counts[category]+=1
    report['objects'][name]={'selection':selection,'target':target.tolist(),'segments':len(motion.pending_segments)}
    (a.output/'planning_report.json').write_text(json.dumps(report,indent=2))
    if a.focus:break
 report['status']='focus_plan_validated' if a.focus and a.focus in report['objects'] else 'all_plans_validated'
except BaseException as error:
 report.update(status='failed',error=str(error),traceback=traceback.format_exc());print(traceback.format_exc())
finally:
 report['native_calls']=sum(len(v['plans']) for v in planner.plans)
 (a.output/'planning_report.json').write_text(json.dumps(report,indent=2))
 (a.output/'direct_plans.json').write_text(json.dumps(planner.plans))
 planner.close()
 for arm in arms.values():arm.close()
