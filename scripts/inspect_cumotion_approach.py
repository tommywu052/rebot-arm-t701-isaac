from pathlib import Path
import json
import sys
import argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT))
from check_cumotion_core import rpc
from t701_pick.sdk_client import SDKArmClient
from t701_pick.task import TOOL_DOWN
from t701_pick.dual_plan import objects_for, query_clearance, state_of

parser=argparse.ArgumentParser()
parser.add_argument('--interval',type=int,default=1)
parser.add_argument('--report',default='outputs/dual-cumotion-pilot-02/trial-01/report.json')
parser.add_argument('--save-fixture')
args=parser.parse_args()
report=json.loads((ROOT/args.report).read_text())
starts, targets={},{}
detected={s:np.array(d['position']) for s,d in report['detections'].items()}
places={'left':np.array([.3,.34,.1175]),'right':np.array([.3,-.34,.1175])}
for side,y in [('left',.34),('right',-.34)]:
    client=SDKArmClient(side=side)
    previous=client.ik([.24,y,.2375],TOOL_DOWN)
    position=client.fk(previous)[:3,3]
    for interval in range(1,args.interval+1):
        alpha=interval/24
        target=position*(1-alpha)+(detected[side]+[0,0,.110])*alpha
        starts[side]=previous
        previous=client.ik(target,TOOL_DOWN,previous)
    targets[side]=previous
    client.close()
start,target=(np.r_[q['left'],q['right']] for q in [starts,targets])
world=[{'id':'table','position':[.37,0,.075],'size':[.4,1,.05],'rotation':np.eye(3).tolist()}]
world += [{'id':s+'_cube','position':v.tolist(),'size':[.035]*3,'rotation':np.eye(3).tolist()} for s,v in detected.items()]
request={'op':'plan','id':'approach-diagnostic','start':start.tolist(),'target':target.tolist(), 'attached_payloads':[],'obstacles':world}
if args.save_fixture:
    fixture=ROOT/args.save_fixture
    fixture.parent.mkdir(parents=True,exist_ok=True)
    fixture.write_text(json.dumps({'source_report':args.report,'interval':args.interval,'request':request},indent=2))
result=rpc(request)
print('native',result['success'])
path=np.array(result['path'])
violation=np.max(np.abs(path-(start+target)/2),axis=0)-(np.abs(target-start)/2+.02)
print('corridor violation',violation)
client=SDKArmClient()
states=[state_of({'left':q[:7],'right':q[7:]},{'left':.075,'right':.075}) for q in path]
objects=objects_for(detected,places,dict(left=False,right=False),dict(left=False,right=False))
clearance=query_clearance(client,states,objects)
print('SDK',clearance)
(ROOT/'outputs/cumotion-service/failure-diagnostic.json').write_text(json.dumps({
    'report':args.report,'interval':args.interval,'corridor_violation_rad':violation.tolist(),
    'maximum_violation_rad':float(max(violation)), 'sdk_guard':clearance},indent=2))
