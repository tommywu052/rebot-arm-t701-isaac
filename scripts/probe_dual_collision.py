from pathlib import Path
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from t701_pick.sdk_offline import SDKOfflineArm
from t701_pick.collision import DualCollisionGuard
sdk=ROOT/'external/reBot-Arm-T701-SDK-main'
guard=DualCollisionGuard(sdk)
right=SDKOfflineArm(sdk,'right')
left=SDKOfflineArm(sdk,'left')
q=right.default_seed
ql=q*np.array([1,-1,-1,1,-1,-1,1])
print('left ready FK',left.fk_tcp(ql))
state={'right':q.tolist(),'left':ql.tolist(),'openings':{'left':.075,'right':.075}}
print(json.dumps(guard.check(state,table={'position':[.37,0,.075],'size':[.40,1.,.05]}),indent=2))
