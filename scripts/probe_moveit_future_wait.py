"""Measure ROS future waiting overhead, without launching a simulated task."""
from pathlib import Path
import json
import threading
import time
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from moveit_msgs.srv import GetMotionPlan
from moveit_msgs.msg import JointConstraint, Constraints
from sensor_msgs.msg import JointState

root=Path(__file__).resolve().parents[1]
fixture=json.loads((root/'tests/fixtures/cumotion_seed_20261210_interval22.json').read_text())['request']
names=json.loads((root/'ros2_ws/src/t701_moveit_config/config/joint_names.json').read_text())
rclpy.init()
node=Node('t701_future_latency_probe')
client=node.create_client(GetMotionPlan,'/plan_kinematic_path',callback_group=ReentrantCallbackGroup())
publisher=node.create_publisher(JointState,'/joint_states',10)
def publish():
 message=JointState(name=names+[f'A_{p}_gripper{f}' for p in ('l','r') for f in ('A','B')],
                    position=fixture['start']+[.0375,-.0375,.0375,-.0375])
 message.header.stamp=node.get_clock().now().to_msg()
 publisher.publish(message)
node.create_timer(.005,publish)
executor=MultiThreadedExecutor(num_threads=4)
executor.add_node(node)
threading.Thread(target=executor.spin,daemon=True).start()
assert client.wait_for_service(timeout_sec=5)
records=[]
for method in ['event','poll','wake']:
 for _ in range(6):
  request=GetMotionPlan.Request(); req=request.motion_plan_request
  req.pipeline_id='cumotion';req.planner_id='TrajectoryOptimizer';req.group_name='both_arms'
  req.allowed_planning_time=2.;req.num_planning_attempts=1
  req.start_state.joint_state=JointState(name=names,position=fixture['start'])
  req.start_state.is_diff=True
  goal=Constraints()
  for name,value in zip(names,fixture['target']):
   goal.joint_constraints.append(JointConstraint(joint_name=name,position=value,tolerance_above=1e-7,tolerance_below=1e-7,weight=1.))
  req.goal_constraints=[goal]
  started=time.perf_counter();future=client.call_async(request)
  event=threading.Event();future.add_done_callback(lambda _,done=event:done.set())
  if method=='wake':executor.wake()
  if method in ('event','wake'):
   assert event.wait(10)
  else:
   while not future.done():
    assert time.perf_counter()-started<10
    event.wait(.001)
  response=future.result().motion_plan_response
  records.append({'method':method,'wall_s':time.perf_counter()-started,
                  'reported_s':response.planning_time,'error_code':response.error_code.val})
print(json.dumps(records,indent=2),flush=True)
(root/'outputs/moveit-future-latency.json').write_text(json.dumps(records,indent=2))
executor.shutdown();node.destroy_node();rclpy.shutdown()
