#!/usr/bin/env python3
"""ROS 2 MoveIt planning gateway and callable, single-robot simulation skill.

Only loopback TCP crosses Windows/WSL. ROS, custom actions and MoveIt stay in
Humble; SDK computation stays in its existing isolated Python environment.
"""
from pathlib import Path
import json
import os
import socketserver
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AllowedCollisionEntry, AttachedCollisionObject, CollisionObject, Constraints, JointConstraint, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from t701_interfaces.action import DualPickPlace

ROOT = Path(os.environ.get('T701_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
CONFIG = ROOT / 'ros2_ws/src/t701_moveit_config/config'
NAMES = json.loads((CONFIG / 'joint_names.json').read_text())
FINGERS = [f'A_{p}_gripper{f}' for p in ('l', 'r') for f in ('A', 'B')]


def wait_future(future, timeout=180):
    done = threading.Event()
    future.add_done_callback(lambda _: done.set())
    if not done.wait(timeout):
        raise TimeoutError('ROS operation timed out')
    return future.result()


def box(name, position, size, frame='base_link'):
    obj = CollisionObject()
    obj.id, obj.header.frame_id, obj.operation = name, frame, CollisionObject.ADD
    shape = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(x) for x in size])
    pose = Pose()
    pose.orientation.w = 1.
    pose.position.x, pose.position.y, pose.position.z = map(float, position)
    obj.primitives, obj.primitive_poses = [shape], [pose]
    return obj


class Gateway(Node):
    def __init__(self):
        super().__init__('t701_skill_gateway')
        self.group = ReentrantCallbackGroup()
        self.planner_lock = threading.Lock()
        self.skill_lock = threading.Lock()
        registry = yaml.safe_load((CONFIG / 'planners.yaml').read_text())
        self.default_pipeline = registry['default_pipeline']
        self.corridor_slack = float(registry.get('joint_corridor_slack_rad', .003))
        self.pipelines = {name: config for name, config in registry['pipelines'].items() if config.get('enabled')}
        self.plan_client = self.create_client(GetMotionPlan, '/plan_kinematic_path', callback_group=self.group)
        self.scene_client = self.create_client(ApplyPlanningScene, '/apply_planning_scene', callback_group=self.group)
        self.state_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.action = ActionServer(self, DualPickPlace, '/t701/dual_pick_place', self.execute,
                                  goal_callback=self.goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
                                  callback_group=self.group)
        self.action_client = ActionClient(self, DualPickPlace, '/t701/dual_pick_place', callback_group=self.group)
        self.last_state = [0.] * 18
        self.attached_objects = set()
        self.world_objects = set()
        # MoveGroup waits for a joint-state publication newer than each request.
        # 10 Hz imposed a ~100 ms/query floor even after GPU optimization.
        self.state_publish_hz = 100.
        self.create_timer(1./self.state_publish_hz, self.publish_state, callback_group=self.group)

    def publish_state(self):
        if self.last_state is not None:
            msg = JointState(name=NAMES + FINGERS, position=list(self.last_state))
            msg.header.stamp = self.get_clock().now().to_msg()
            self.state_pub.publish(msg)

    def goal(self, request):
        try:
            self.output_path(request.output_directory)
            if not 0 <= request.obstacle_count <= 8:
                raise ValueError('Use zero to eight tabletop obstacles')
            if (request.planner_pipeline or self.default_pipeline) not in self.pipelines:
                raise ValueError('Pipeline is not enabled; cuMotion requires separate commissioning')
            if not self.skill_lock.acquire(blocking=False):
                return GoalResponse.REJECT
            return GoalResponse.ACCEPT
        except Exception as error:
            self.get_logger().error(str(error))
            return GoalResponse.REJECT

    def output_path(self, relative):
        output = (ROOT / relative).resolve()
        if not relative or not output.is_relative_to(ROOT / 'outputs') or output == ROOT / 'outputs':
            raise ValueError('output_directory must be a child of project outputs/')
        if (output / 'report.json').exists():
            raise ValueError('Choose a new output_directory; existing reports are preserved')
        return output

    def execute(self, handle):
        result = DualPickPlace.Result()
        try:
            output = self.output_path(handle.request.output_directory)
            output.mkdir(parents=True, exist_ok=True)
            windows_root = subprocess.check_output(['wslpath', '-w', str(ROOT)], text=True).strip()
            command = ['/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe', '-NoProfile',
                       '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File',
                       windows_root + '\\scripts\\invoke_moveit_trial.ps1', '-Seed', str(handle.request.seed),
                       '-OutputDirectory', handle.request.output_directory,
                       '-PlannerPipeline', handle.request.planner_pipeline or self.default_pipeline,
                       '-ObstacleCount',str(handle.request.obstacle_count)]
            phase = None
            with (output / 'skill-launch.log').open('w') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                began = time.monotonic()
                while process.poll() is None:
                    if handle.is_cancel_requested or time.monotonic() - began > 600:
                        (output / 'cancel.request').touch()
                    events = output / 'events.jsonl'
                    lines = events.read_text(errors='replace').splitlines() if events.exists() else []
                    try:
                        event = json.loads(lines[-1]) if lines else {'event': 'starting_isaac_sim'}
                    except ValueError:
                        event = {'event': 'running'}
                    detail = json.dumps(event)
                    if detail != phase:
                        handle.publish_feedback(DualPickPlace.Feedback(phase=event['event'], detail=detail))
                        phase = detail
                    time.sleep(.2)
            report_path = output / 'report.json'
            report = json.loads(report_path.read_text()) if report_path.exists() else {'error': 'Simulator failed to start; inspect skill-launch.log'}
            result.success = process.returncode == 0 and report.get('status') == 'passed'
            result.report_json = json.dumps(report)
            result.video_path = report.get('video', '')
            (output / 'skill_result.json').write_text(json.dumps({'action': '/t701/dual_pick_place',
                'seed': handle.request.seed, 'success': result.success, 'canceled': handle.is_cancel_requested,
                'simulator_returncode': process.returncode, 'report': report}, indent=2))
            if handle.is_cancel_requested:
                handle.canceled()
            elif result.success:
                handle.succeed()
            else:
                handle.abort()
        except Exception as error:
            result.success, result.report_json = False, json.dumps({'error': str(error)})
            handle.abort()
        finally:
            self.skill_lock.release()
        return result

    def scene(self, request):
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        state = [float(x) for x in request['waypoints'][0]]
        gaps = request['openings']
        state += [v for side in ('left', 'right') for v in (gaps[side] / 2, -gaps[side] / 2)]
        self.last_state = state
        scene.robot_state.joint_state = JointState(name=NAMES + FINGERS, position=state)
        scene.world.collision_objects = [box('table', [.37, 0., .075], [.40, 1., .05])]
        srdf = ET.parse(CONFIG / 't701.srdf').getroot()
        links = [x.get('name') for x in ET.parse(CONFIG / 't701.urdf').getroot().findall('link')]
        acm_names = links + ['table'] + [item['name'] for item in request['objects']]
        current_world={item['name'] for item in request['objects'] if not item.get('held_by')}
        # Attaching a cube already removes its world object inside MoveIt.
        # Explicitly remove only objects absent from the entire next request.
        for name in self.world_objects-{item['name'] for item in request['objects']}:
            scene.world.collision_objects.append(CollisionObject(id=name,operation=CollisionObject.REMOVE))
        allowed = {frozenset((e.get('link1'), e.get('link2'))) for e in srdf.findall('disable_collisions')}
        for item in request['objects']:
            name = item['name']
            owner = item.get('allow_gripper')
            if owner is None:
                scene.world.collision_objects.append(box(name,item['position'],item['size']))
                continue
            prefix = owner[0]
            touches = [f'{prefix}_gripper{f}_link' for f in ('A', 'B')]
            allowed.update(frozenset((name, link)) for link in touches)
            if name in self.attached_objects and not item.get('held_by'):
                removed = AttachedCollisionObject(link_name=f'{prefix}_joint7_link')
                removed.object.id, removed.object.operation = name, CollisionObject.REMOVE
                scene.robot_state.attached_collision_objects.append(removed)
            if item.get('held_by'):
                if name not in self.attached_objects:
                    attached = AttachedCollisionObject(link_name=f'{prefix}_joint7_link', touch_links=touches)
                    attached.object = box(name, [.188, 0., 0.], [.035] * 3, f'{prefix}_joint7_link')
                    scene.robot_state.attached_collision_objects.append(attached)
                allowed.add(frozenset((name, 'table')))
            else:
                scene.world.collision_objects.append(box(name, item['position'], [.035] * 3))
        scene.allowed_collision_matrix.entry_names = acm_names
        scene.allowed_collision_matrix.entry_values = [AllowedCollisionEntry(enabled=[
            a == b or frozenset((a, b)) in allowed for b in acm_names]) for a in acm_names]
        response = wait_future(self.scene_client.call_async(ApplyPlanningScene.Request(scene=scene)))
        if not response.success:
            raise RuntimeError('MoveIt rejected planning scene')
        self.attached_objects = {item['name'] for item in request['objects'] if item.get('held_by')}
        self.world_objects = {item['name'] for item in request['objects'] if not item.get('held_by')}
        return state

    def plan(self, request):
        with self.planner_lock:
            pipeline = request.get('pipeline', self.default_pipeline)
            if pipeline not in self.pipelines:
                raise ValueError('Requested pipeline is not enabled')
            planner = self.pipelines[pipeline]
            if not self.plan_client.wait_for_service(timeout_sec=3) or not self.scene_client.wait_for_service(timeout_sec=3):
                raise RuntimeError('MoveIt services unavailable')
            full = self.scene(request)
            path, stats = [request['waypoints'][0]], []
            for start, target in zip(request['waypoints'][:-1], request['waypoints'][1:]):
                if np.max(np.abs(np.array(start) - target)) < 1e-8:
                    continue
                service = GetMotionPlan.Request()
                req = service.motion_plan_request
                req.pipeline_id, req.planner_id, req.group_name = pipeline, planner.get('planner_id', ''), 'both_arms'
                req.allowed_planning_time, req.num_planning_attempts = 2., 1
                req.max_velocity_scaling_factor, req.max_acceleration_scaling_factor = .5, .5
                req.start_state.joint_state = JointState(name=NAMES + FINGERS, position=list(start) + full[14:])
                req.start_state.is_diff = True
                goal = Constraints(name='sdk_cartesian_waypoint')
                corridor = Constraints(name='local_joint_corridor')
                for name, a, b in zip(NAMES, start, target):
                    goal.joint_constraints.append(JointConstraint(joint_name=name, position=float(b),
                        tolerance_above=1e-7, tolerance_below=1e-7, weight=1.))
                    corridor.joint_constraints.append(JointConstraint(joint_name=name, position=float((a+b)/2),
                        tolerance_above=float(abs(a-b)/2+self.corridor_slack),
                        tolerance_below=float(abs(a-b)/2+self.corridor_slack), weight=1.))
                req.goal_constraints, req.path_constraints = [goal], corridor
                began = time.perf_counter()
                response = wait_future(self.plan_client.call_async(service), 30).motion_plan_response
                wall_time = time.perf_counter() - began
                if response.error_code.val != 1:
                    stats.append({'planning_time_s':response.planning_time,'points':0,
                                  'service_wall_time_s':wall_time,'error_code':response.error_code.val})
                    return {'success':False,'error':f'{pipeline} failed for {request["phase"]}: MoveIt error {response.error_code.val}',
                            'path':[],'plans':stats,'pipeline':pipeline,'plugin':planner['plugin'],
                            'planner_id':planner.get('planner_id',''),'group':'both_arms'}
                trajectory = response.trajectory.joint_trajectory
                order = [list(trajectory.joint_names).index(name) for name in NAMES]
                points = [[float(p.positions[i]) for i in order] for p in trajectory.points]
                if (not points or np.max(np.abs(np.array(points[-1])-target)) > .0001
                        or np.max(np.abs(np.array(points[0])-start)) > .00001):
                    raise RuntimeError('MoveIt endpoint mismatch')
                path.extend(points[1:])
                stats.append({'planning_time_s': response.planning_time, 'points': len(points),
                              'service_wall_time_s': wall_time, 'error_code': response.error_code.val})
            if len(path) == 1:
                path.append(path[0])
            return {'success':True,'path': path, 'plans': stats, 'pipeline': pipeline, 'plugin': planner['plugin'],
                    'planner_id': planner.get('planner_id', ''), 'group': 'both_arms'}

    def request(self, message):
        if message['op'] == 'hello':
            return {'backend': 'moveit2', 'ros_distro': 'humble', 'joint_names': NAMES,
                    'ready': self.plan_client.service_is_ready(), 'skill': '/t701/dual_pick_place',
                    'enabled_pipelines': list(self.pipelines), 'pipelines': self.pipelines,
                    'cumotion_enabled': 'cumotion' in self.pipelines,
                    'joint_state_publish_rate_hz': self.state_publish_hz}
        if message['op'] == 'plan':
            return self.plan(message)
        if message['op'] == 'state':
            values = message['positions']
            if len(values) != 18 or not np.all(np.isfinite(values)):
                raise ValueError('Expected 18 finite URDF joint values')
            self.last_state = [float(x) for x in values]
            self.publish_state()
            return {'published': True}
        if message['op'] == 'skill':
            goal = DualPickPlace.Goal(seed=int(message['seed']), output_directory=message['output'],
                                     planner_pipeline=message.get('pipeline', self.default_pipeline),
                                     obstacle_count=int(message.get('obstacle_count',0)))
            handle = wait_future(self.action_client.send_goal_async(goal), 10)
            if not handle.accepted:
                raise RuntimeError('Skill rejected: busy, existing output, or invalid destination')
            result = wait_future(handle.get_result_async(), 700)
            return {'success': result.result.success, 'status': result.status,
                    'report': json.loads(result.result.report_json), 'video': result.result.video_path}
        raise ValueError('Unknown gateway operation')


def main():
    rclpy.init()
    node = Gateway()
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                try:
                    response = {'ok': True, 'result': node.request(json.loads(line))}
                except Exception as error:
                    node.get_logger().error(str(error))
                    response = {'ok': False, 'error': str(error)}
                self.wfile.write((json.dumps(response, allow_nan=False) + '\n').encode())
                self.wfile.flush()
    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True
    with Server(('127.0.0.1', 18702), Handler) as server:
        print('T701 MoveIt gateway ready on 18702', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
