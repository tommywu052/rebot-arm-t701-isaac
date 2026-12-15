"""In-process cuMotion, ROS-free scene/attachment management and mesh checks."""
from pathlib import Path
import os
import time
import xml.etree.ElementTree as ET
import numpy as np
import cumotion
from t701_pick.cumotion_core import Planner
from t701_pick.sdk_client import SDKArmClient
from t701_pick.dual_plan import TABLE, state_of

ROOT=Path(__file__).resolve().parents[1]


class DirectCuMotion:
    def __init__(self, output, *, table=TABLE, payload_size=None, free_space_phases=(), single_payloads=False,world_grippers=False,world_wrists=False,esdf_path=None, tcp_from_payload=None):
        began=time.perf_counter()
        self.table = table
        self.free_space_phases = set(free_space_phases)
        self.single_payloads = single_payloads
        self.world_grippers=world_grippers
        self.core=Planner(Path(output)/'cumotion_native_calls.jsonl', payload_size=payload_size, single_payloads=single_payloads,world_grippers=world_grippers,world_wrists=world_wrists,esdf_path=esdf_path, tcp_from_payload=tcp_from_payload)
        sorting = self.core.configuration['sorting_motion']
        self.bounded_phases = self.free_space_phases.intersection(sorting['phases']) if world_grippers else set()
        self.joint_margin = float(sorting['joint_margin_rad'])
        if not np.isfinite(self.joint_margin) or self.joint_margin <= 0:
            raise ValueError('Invalid sorting joint margin')
        self.validator=SDKArmClient(timeout=180.)
        if not self.validator.metadata.get('mesh_validation'):
            raise RuntimeError('SDK service needs ROS-free triangle-mesh validation')
        self.plans=[];self.scene_events=[];self.attached=set()
        self.pipeline='cumotion'
        self.metadata={**self.core.request({'op':'hello'}),'backend':'cumotion_direct_in_process',
            'pid':os.getpid(),'ros_required':False,'moveit_used':False,'cumotion_transport':'Python call in Isaac Sim process',
            'native_module':cumotion.__file__,'native_version':cumotion.__version__,
            'bounded_first_phases':sorted(self.bounded_phases),
            'validation':'WSL Coal original triangle meshes + retained independent SDK convex guard',
            'initialization_s':time.perf_counter()-began,
            'pipelines':{'cumotion':{'plugin':'t701_direct_cumotion/NativeLibrary','planner_id':'TrajectoryOptimizer'}}}
        robot=ET.parse(ROOT/'ros2_ws/src/t701_moveit_config/config/t701.urdf').getroot()
        names=[f'A_{s}_joint{i}_link' for s in ('l','r') for i in range(1,8)]
        self.lower=np.array([float(robot.find(f"joint[@name='{n}']/limit").get('lower')) for n in names])
        self.upper=np.array([float(robot.find(f"joint[@name='{n}']/limit").get('upper')) for n in names])

    def mesh_check(self,points,gaps,objects):
        states=[state_of({'left':q[:7],'right':q[7:]},gaps) for q in points]
        result=self.validator.request('mesh_collision',states=states,table=self.table,objects=objects)
        if not result['safe']:
            raise RuntimeError('Triangle-mesh validation rejected path: '+str(result))
        return result

    def plan_paths(self,phase,paths,openings,objects, *, fixed_sides=()):
        began=time.perf_counter()
        joined=np.concatenate([paths[s] for s in ('left','right')],axis=1)
        entry={'phase':phase,'requested_waypoints':joined.tolist(),'openings':openings,'objects':objects,
            'plans':[],'success':False,'pipeline':'cumotion','plugin':'t701_direct_cumotion/NativeLibrary','group':'both_arms'}
        self.plans.append(entry)
        try:
            if np.any(joined<self.lower-1e-7) or np.any(joined>self.upper+1e-7):
                raise ValueError('SDK waypoints exceed physical joint limits')
            attached={o['name'] for o in objects if o.get('held_by')}
            if len(attached) not in ((0,1,2) if self.single_payloads else (0,2)):
                raise ValueError('This task requires zero or two attached payloads')
            self.scene_events.append({'phase':phase,'attached':sorted(attached),
                'attach':sorted(attached-self.attached),'detach':sorted(self.attached-attached),
                'world':['table']+[o['name'] for o in objects if not o.get('held_by')]})
            self.attached=attached
            world=[{'id':'table',**self.table,'rotation':np.eye(3).tolist()}]
            world += [{'id':o['name'],'position':o['position'],
                'size':o.get('physical_size', [.035]*3) if o.get('allow_gripper') else o['size'],
                'rotation':o.get('rotation',np.eye(3).tolist())} for o in objects if not o.get('held_by') and not o.get('native_exclude') and not (self.world_grippers and o.get('allow_gripper'))]
            mesh_began=time.perf_counter()
            endpoint_check=self.mesh_check(joined,openings,objects)
            entry['endpoint_validation_s']=time.perf_counter()-mesh_began
            path=[joined[0]]
            for index,(start,target) in enumerate(zip(joined[:-1],joined[1:])):
                if np.max(np.abs(start-target))<1e-8:
                    continue
                bounded_first = phase in self.bounded_phases
                if phase in self.free_space_phases and not bounded_first:
                    lower, upper = self.lower.copy(), self.upper.copy()
                else:
                    margin = self.joint_margin if bounded_first else .02
                    lower = np.maximum(self.lower, np.minimum(start,target) - margin)
                    upper = np.minimum(self.upper, np.maximum(start,target) + margin)
                for side in fixed_sides:
                    indices = slice(0,7) if side == 'left' else slice(7,14)
                    if np.max(np.abs(start[indices]-target[indices])) > 1e-7:
                        raise ValueError('Stationary arm has different endpoints')
                    lower[indices] = np.maximum(self.lower[indices],start[indices]-.0001)
                    upper[indices] = np.minimum(self.upper[indices],start[indices]+.0001)
                call_began=time.perf_counter()
                result=self.core.request({'op':'plan','id':phase+':'+str(index),'start':start.tolist(),'target':target.tolist(),
                    'bounded_first':bounded_first,
                    'position_lower':lower.tolist(),'position_upper':upper.tolist(),
                    'attached_payloads':sorted(attached),'obstacles':world,'gripper_openings':dict(openings)})
                stats={'planning_time_s':result['backend_compute_s'],'service_wall_time_s':time.perf_counter()-call_began,
                    'error_code':1 if result['success'] else -1,'native':{k:v for k,v in result.items() if k!='path'}}
                entry['plans'].append(stats)
                if not result['success']:
                    raise RuntimeError('Native cuMotion failed: '+result['status'])
                points=np.asarray(result['path'])
                if np.any(points<lower-1e-7) or np.any(points>upper+1e-7):
                    raise RuntimeError('Direct cuMotion joint corridor violation')
                previous=start
                # MoveIt gateway drops each interval's duplicate first state.
                for point in points[1:]:
                    count=max(1,int(np.ceil(np.max(np.abs(point-previous))/.003)))
                    path.extend(previous+(point-previous)*k/count for k in range(1,count+1))
                    previous=point
                stats['points']=len(points)
            if len(path)==1:
                path.append(path[0].copy())  # Keep finger sweep sampling for close/release.
            mesh_began=time.perf_counter()
            entry['path']=np.asarray(path).tolist()
            path_check=self.mesh_check(path,openings,objects)
            entry.update(path_validation_s=time.perf_counter()-mesh_began,
                mesh_samples=endpoint_check['samples']+path_check['samples'],path=np.asarray(path).tolist(),success=True)
            result=np.asarray(path)
            return {'left':result[:,:7],'right':result[:,7:]}
        except Exception as error:
            entry['error']=str(error)
            raise
        finally:
            entry['request_wall_time_s']=time.perf_counter()-began

    def request(self,op,**fields):
        if op!='state':
            raise ValueError('Unknown direct planner operation')
        return {'published':False,'state_source':'Isaac articulation; ROS publisher unnecessary'}

    def close(self):
        self.validator.close()
