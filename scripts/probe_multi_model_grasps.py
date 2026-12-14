"""Read-only pickup AND placement validation of actual model candidates."""
from pathlib import Path
import json,sys
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from t701_pick.multi_sorting import tray_layout
from t701_pick.multi_grasp_selection import select_for_tray
from t701_pick.sdk_client import SDKArmClient
from t701_pick.task import TOOL_DOWN
from t701_pick.dual_plan import SNACK_TABLE
folder=ROOT/'outputs/multi-object-sorting/attempt-02'
print('loading observations',flush=True)
obs=np.load(folder/'capture/observation.npz');data=json.loads((folder/'pose/report.json').read_text())['objects']
candidates=json.loads((folder/'graspgenx/grasps.json').read_text())['objects'];trays=tray_layout()
arms={s:SDKArmClient(port=18712,side=s,timeout=180) for s in ('left','right')}
print('SDK connected; resolving ready posture',flush=True)
q={s:arms[s].ik([.24,.34 if s=='left' else -.34,.2375],TOOL_DOWN) for s in arms}
print('ready solved',flush=True)
poses={n:obs['world_from_optical']@v['optical_from_object'] for n,v in data.items()}
owners={n:'left' if p[1,3]>0 else 'right' for n,p in poses.items()};sizes={n:v['size_m'] for n,v in data.items()}
obstacles=[]
for c,t in trays.items():
 x,y=t['center'];sx,sy=t['size']
 obstacles.append({'name':c+'_plate_base','position':[x,y,.102],'size':[sx,sy,.004],'static':True})
 for i,(p,size) in enumerate([([x-sx/2,y,.108],[.003,sy,.012]),([x+sx/2,y,.108],[.003,sy,.012]),([x,y-sy/2,.108],[sx,.003,.012]),([x,y+sy/2,.108],[sx,.003,.012])]):
  obstacles.append({'name':c+f'_rim_{i}','position':p,'size':size,'static':True})
motion=SimpleNamespace(arms=arms,q=q,poses=poses,owners=owners,sizes=sizes,obstacles=obstacles,gaps=dict.fromkeys(arms,.075),table=SNACK_TABLE)
motion.diagnostic=True
rows=[]
for n in sorted(poses,key=lambda n:abs(poses[n][1,3])):
 c=data[n]['category']
 if c not in trays:continue
 print('selecting '+n,flush=True)
 try:
  g,s,t=select_for_tray(candidates[n],n,motion,trays[c],int(n[-2:])-1)
  row={'name':n,'passed':True,'selection':s,'target':t.tolist()}
 except Exception as e:row={'name':n,'passed':False,'error':str(e)}
 rows.append(row);print(json.dumps(row),flush=True)
for arm in arms.values():arm.close()
(ROOT/'outputs/multi-grasp-feasibility.json').write_text(json.dumps(rows,indent=2))
