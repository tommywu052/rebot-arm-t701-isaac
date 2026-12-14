from pathlib import Path
import time
import numpy as np
import cumotion as c

root = Path(__file__).resolve().parents[1]
dist = root / 'external/cumotion-standalone/v1.1.0/cumotion-1.1.0-cuda13.0-windows-x86_64'
robot = c.load_robot_from_file(str(dist/'content/nvidia/shared/franka.xrdf'),
                             str(dist/'content/third_party/franka/franka.urdf'))
world = c.create_world()
view = world.add_world_view()
config = c.create_default_trajectory_optimizer_config(robot, robot.tool_frame_names()[0], view)
optimizer = c.create_trajectory_optimizer(config)
q = robot.default_cspace_configuration()
target = np.array(q).copy()
target[0] += .02
for i in range(2):
    start = time.perf_counter()
    result = optimizer.plan_to_cspace_target(q, c.TrajectoryOptimizer.CSpaceTarget(target))
    print(c.__version__, result.status(), time.perf_counter()-start, flush=True)
    if result.trajectory() is not None:
        print(result.trajectory().eval(result.trajectory().domain().upper), flush=True)
