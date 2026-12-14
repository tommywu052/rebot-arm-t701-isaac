from pathlib import Path
import sys,json,time
import numpy as np
import yaml
import cumotion as c
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from t701_pick.cumotion_bounds import constrained_optimizer
assets=ROOT/'outputs/assets/cumotion'
request=json.loads((ROOT/'outputs/cumotion-service/bounded-replans.jsonl').read_text().splitlines()[-1])['request']
world=c.create_world();view=world.add_world_view()
for item in request['obstacles']:
    ob=c.create_obstacle(c.Obstacle.Type.CUBOID)
    ob.set_attribute(c.Obstacle.Attribute.SIDE_LENGTHS,np.array(item['size'],dtype=float))
    world.add_obstacle(ob,c.Pose3.from_translation(np.array(item['position'],dtype=float)))
view.update()
base=yaml.safe_load((ROOT/'ros2_ws/src/t701_moveit_config/config/cumotion_optimizer.yaml').read_text())['parameters']
for iterations in (1,2,4,8,16):
    p={**base,'trajopt/lbfgs/initial_iterations':iterations}
    robot,opt=constrained_optimizer((assets/'t701.urdf').read_text(),yaml.safe_load((assets/'t701_open.xrdf').read_text()),p,view,request['start'],request['position_lower'],request['position_upper'])
    t=time.perf_counter();r=opt.plan_to_cspace_target(np.array(request['start']),c.TrajectoryOptimizer.CSpaceTarget(np.array(request['target'])))
    print(iterations,str(r.status()),time.perf_counter()-t,flush=True)
