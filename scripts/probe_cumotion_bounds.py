"""Native constrained-model feasibility/latency probe on saved joint targets."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import yaml
import cumotion as c
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from t701_pick.cumotion_bounds import constrained_optimizer

c.set_log_level(c.LogLevel.ERROR)
assets=ROOT/'outputs/assets/cumotion'
urdf=(assets/'t701.urdf').read_text()
data=yaml.safe_load((assets/'t701_open.xrdf').read_text())
settings=yaml.safe_load((ROOT/'ros2_ws/src/t701_moveit_config/config/cumotion_optimizer.yaml').read_text())['parameters']
world=c.create_world();view=world.add_world_view()
fixture=json.loads((ROOT/'tests/fixtures/cumotion_seed_20261210_interval22.json').read_text())['request']
for obj in fixture['obstacles']:
    obstacle=c.create_obstacle(c.Obstacle.Type.CUBOID)
    obstacle.set_attribute(c.Obstacle.Attribute.SIDE_LENGTHS,np.array(obj['size'],dtype=float))
    world.add_obstacle(obstacle,c.Pose3.from_translation(np.array(obj['position'],dtype=float)))
view.update()
start,target=np.array(fixture['start']),np.array(fixture['target'])
records=[]
for i in range(8):
    began=time.perf_counter()
    description,optimizer=constrained_optimizer(urdf,data,settings,view,start,
        np.minimum(start,target)-.02,np.maximum(start,target)+.02)
    built=time.perf_counter()
    result=optimizer.plan_to_cspace_target(start,c.TrajectoryOptimizer.CSpaceTarget(target))
    record={'model_s':built-began,'total_s':time.perf_counter()-began,'status':str(result.status())}
    if result.status()==c.TrajectoryOptimizer.Results.Status.SUCCESS:
        tr=result.trajectory();domain=tr.domain()
        path=np.array([tr.eval(float(t)) for t in np.linspace(domain.lower,domain.upper,65)])
        record['corridor_excess']=float(np.max(np.abs(path-(start+target)/2)-(np.abs(target-start)/2+.02)))
    records.append(record)
print(json.dumps(records,indent=2))
(ROOT/'outputs/cumotion-native-bounds-probe.json').write_text(json.dumps(records,indent=2))
