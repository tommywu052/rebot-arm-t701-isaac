from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT))
from check_cumotion_core import rpc
from t701_pick.sdk_client import SDKArmClient
from t701_pick.dual_plan import state_of, query_clearance

r = np.array([-.47787269,-1.26479591,.69138553,-1.65971661,-1.32694088,-.27872627,2.97318463])
start = np.r_[r*[1,-1,-1,1,-1,-1,1], r]
target = start.copy()
target[[0,7]] += .002
result = rpc({'op':'plan','id':'diagnostic','start':start.tolist(),'target':target.tolist(),'attached_payloads':[],
              'obstacles':[{'id':'table','position':[.37,0,.075],'size':[.4,1,.05],'rotation':np.eye(3).tolist()}]})
path = np.asarray(result['path'])
print('start',start)
print('max deviation from midpoint',np.max(np.abs(path-(start+target)/2),axis=0))
client = SDKArmClient()
states = [state_of({'left':q[:7],'right':q[7:]},{'left':.075,'right':.075}) for q in path]
print('SDK guard',query_clearance(client,states))
