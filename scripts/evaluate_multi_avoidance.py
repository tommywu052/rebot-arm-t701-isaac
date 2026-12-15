"""Review-only direct-joint references; never sends motion commands."""
from pathlib import Path
import argparse,csv,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from t701_pick.sdk_client import SDKArmClient
from t701_pick.dual_plan import state_of,SNACK_TABLE
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args()
report=json.loads((a.folder/'sorting_report.json').read_text())
plans=json.loads((a.folder/'direct_plans.json').read_text())
names={v['name'] for v in report['initial_scene_configuration']['objects']}
selected={}
executed={(s['object'],s['phase']):s['path_sha256'] for s in report.get('executed_segments',[])}
for entry in plans:
    if entry['phase'] not in ('sort_transfer','sort_retreat') or not entry.get('success'):continue
    known={o['name'][8:] for o in entry['objects'] if o['name'].startswith('support_')}
    active=names-known
    if len(active)!=1:continue
    name=active.pop()
    if name not in report.get('completed',[]):continue
    key=(name,entry['phase'])
    if executed and executed.get(key)!=hashlib.sha256(np.asarray(entry['path'],dtype='<f8').tobytes()).hexdigest():
        continue
    selected[key]=entry
if report['status']=='passed' and len(selected)!=2*len(report['completed']):
    raise ValueError('Missing executed transfer or retreat')
rows=[];arm=SDKArmClient(port=18712,timeout=180)
try:
    for (name,phase),entry in selected.items():
        start,end=np.array(entry['path'])[[0,-1]]
        count=max(1,int(np.ceil(np.max(np.abs(end-start))/.003)))
        points=np.linspace(start,end,count+1)
        states=[state_of({'left':q[:7],'right':q[7:]},entry['openings']) for q in points]
        result=arm.request('mesh_collision',states=states,table=SNACK_TABLE,objects=entry['objects'])
        pair=result.get('pair',[])
        rows.append({'object':name,'phase':phase,'planned_path_CAD_validated':True,
            'unexecuted_direct_joint_reference_safe':result['safe'],'reference_samples':len(states),
            'reference_first_collision_pair':' / '.join(pair),
            'reference_collision_involves_nvblox_obstacle':any('nvblox_obstacle_' in s for s in pair)})
finally:arm.close()
artifact={'purpose':'Post-hoc comparison only. Direct-joint references were never executed.',
          'reference_world':'Each reference uses the planning geometry recorded for the selected phase. This is an offline comparison.',
          'reference_max_joint_step_rad':.003,'rows':rows}
(a.folder/'avoidance_comparison.json').write_text(json.dumps(artifact,indent=2))
with (a.folder/'avoidance_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['object']);writer.writeheader();writer.writerows(rows)
print(json.dumps({'phases':len(rows),'references_blocked_by_nvblox':sum(r['reference_collision_involves_nvblox_obstacle'] for r in rows)}))
