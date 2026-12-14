"""Read-only CAD feasibility of a proposed mixed layout, not an execution."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from t701_pick.snack_plan import select_grasp
from t701_pick.stack_plan import scene_objects,flat_object_pose
from t701_pick.dual_plan import state_of
from scipy.spatial.transform import Rotation
prefix=(ROOT/'scripts/probe_multi_model_grasps.py').read_text().split('rows=[]')[0]
prefix=prefix.replace("folder=ROOT/'outputs/multi-object-sorting/attempt-02'","folder=ROOT/'outputs/multi-object-sorting/attempt-05'")
exec(prefix)
for name,sign in [('oreo_01',1),('chips_01',-1)]:
    delta=np.array([.275,sign*.10,poses[name][2,3]])-poses[name][:3,3]
    poses[name][:3,3]+=delta
    arrays=np.asarray(candidates[name]['world_from_tcp']);arrays[:,:3,3]+=delta
    candidates[name]['world_from_tcp']=arrays.tolist()
for name,sign in [('yellow_01',1),('green_01',-1)]:
    old=poses[name].copy();new=old.copy();new[:3,:3]=Rotation.from_euler('z',-sign*18,degrees=True).as_matrix()@old[:3,:3]
    new[:3,3]=[.32,sign*.05,old[2,3]];delta=new@np.linalg.inv(old);poses[name]=new
    candidates[name]['world_from_tcp']=(delta@np.asarray(candidates[name]['world_from_tcp'])).tolist()
for name,sign in [('yellow_02',1),('green_02',-1)]:
    delta=np.array([.30,sign*.28,poses[name][2,3]])-poses[name][:3,3];poses[name][:3,3]+=delta
    arrays=np.asarray(candidates[name]['world_from_tcp']);arrays[:,:3,3]+=delta;candidates[name]['world_from_tcp']=arrays.tolist()
for name,sign in [('red_01',1),('blue_01',-1)]:poses[name][:3,3]=[.49,sign*.12,.1175]
rows=[]
for name in sorted(poses):
    if data[name]['category'] not in trays:continue
    side=owners[name];arm=arms[side];errors=[]
    observed=dict(poses)
    if data[name]['category'] in ('yellow','green'):
        box_class='oreo' if side=='left' else 'chips';tray=trays[box_class]
        amount=1 if name.endswith('01') else 3
        for number in range(1,amount+1):
            box_name=f'{box_class}_{number:02d}'
            observed[box_name]=flat_object_pose(poses[box_name],tray['slots'][number-1],.122,tray['yaw'])
    def check(grasp,selection):
        try:
            contact=arm.ik(grasp[:3,3],grasp[:3,:3],selection['pregrasp_q'],iterations=1000,qp_iterations=0)
            state=dict(q);state[side]=contact;gap=dict.fromkeys(arms,.075);gap[side]=.05
            result=arm.request('mesh_collision',states=[state_of(state,gap)],table=SNACK_TABLE,
                objects=scene_objects(observed,owners,name,grasp,sizes=sizes)+obstacles)
            if not result['safe']:errors.append(result.get('pair'))
            return result['safe'],result
        except RuntimeError as e:return False,str(e)
    try:
        grasp,selection=select_grasp(candidates[name],poses[name],arm=arm,initial_q=q[side],object_size=sizes[name],
            placement_validator=check,ik_qp_iterations=0,max_opening=min(sizes[name][:2])+.002,contact_offset_m=.012 if max(sizes[name])>.06 else .020)
        row={'name':name,'safe_source':True,'candidate':selection['candidate_index']}
    except ValueError:row={'name':name,'safe_source':False,'pairs':errors}
    rows.append(row);print(json.dumps(row),flush=True)
for arm in arms.values():arm.close()
(ROOT/'outputs/source-clearance-probe-04.json').write_text(json.dumps(rows,indent=2))
