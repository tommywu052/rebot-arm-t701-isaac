"""Shared native cuMotion solver for TCP and Isaac in-process backends."""
from pathlib import Path
import json
import hashlib
import threading
import time
import numpy as np
import yaml
import cumotion as c

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'outputs/assets/cumotion'
from t701_pick.cumotion_bounds import constrained_optimizer


class Planner:
    def __init__(self, events_path=None, *, payload_size=None, single_payloads=False,world_grippers=False,world_wrists=False,esdf_path=None,tcp_from_payload=None):
        self.lock = threading.Lock()
        self.models = {}
        self.events = Path(events_path) if events_path is not None else ROOT / 'outputs/cumotion-service/plans.jsonl'
        self.events.parent.mkdir(parents=True, exist_ok=True)
        c.set_log_level(c.LogLevel.ERROR)
        self.configuration = yaml.safe_load((ROOT/'ros2_ws/src/t701_moveit_config/config/cumotion_optimizer.yaml').read_text())
        self.warmup = []
        self.single_payloads = single_payloads
        self.world_grippers=world_grippers
        self.carry_info = {'size_tool_xyz_m':[.050,.045,.094],'center_from_joint7_x_m':.196}
        if tcp_from_payload is not None:
            if payload_size is None or not (world_grippers and single_payloads):
                raise ValueError('Measured payload needs dimensions and single-payload world grippers')
            # URDF payload frame is 8 mm forward of TCP along joint7 X.
            local = np.array(tcp_from_payload, dtype=float, copy=True)
            local[0,3] -= .008
            self.carry_info = {'size_m':list(payload_size),'payload_link_from_object':local.tolist()}
        self.esdf=None
        self.dense_grippers=None;self.dense_gripper_sha256=None
        self.dense_wrist_sha256=None
        if world_grippers:
            geometry_path=ASSETS/'world_grippers_dense.json'
            self.dense_grippers=json.loads(geometry_path.read_text())['spheres']
            self.dense_gripper_sha256=hashlib.sha256(geometry_path.read_bytes()).hexdigest()
            if world_wrists:
                wrist_path=ASSETS/'world_wrists_5mm.json'
                self.dense_grippers.update(json.loads(wrist_path.read_text())['spheres'])
                self.dense_wrist_sha256=hashlib.sha256(wrist_path.read_bytes()).hexdigest()
        modes = ('open', 'held', 'left_held', 'right_held') if single_payloads else ('open', 'held')
        if world_grippers:
            modes += ('left_released','right_released','left_pick','right_pick','left_carry','right_carry')
        for mode in modes:
            has_payload=mode in ('held','left_held','right_held','left_carry','right_carry')
            xrdf_path = ASSETS / ('t701_held.xrdf' if has_payload else 't701_open.xrdf')
            xrdf_data = yaml.safe_load(xrdf_path.read_text())
            if has_payload and payload_size is not None:
                length, width, height = payload_size
                # The wrist's local Z axis is parallel to the carton length.
                half_segment = length / 6
                radius = float(np.linalg.norm([height / 2, width / 2, half_segment]))
                for side in ('left', 'right'):
                    xrdf_data['default_joint_positions'][f'A_{side[0]}_gripperA'] = .0147 if world_grippers else (width - .008) / 2
                    xrdf_data['geometry']['self']['spheres'][f'{side}_payload'] = [
                        {'center': [0., 0., offset], 'radius': radius}
                        for offset in (-2 * half_segment, 0., 2 * half_segment)
                    ]
                    if tcp_from_payload is not None:
                        for sphere in xrdf_data['geometry']['self']['spheres'][f'{side}_payload']:
                            sphere['center'] = (local[:3,3]+local[:3,0]*sphere['center'][2]).tolist()
                        xrdf_data['default_joint_positions'][f'A_{side[0]}_gripperA'] = width/2
                if mode in ('left_held', 'right_held','left_carry','right_carry'):
                    inactive = 'right' if mode.startswith('left_') else 'left'
                    frame = inactive+'_payload'
                    xrdf_data['default_joint_positions'][f'A_{inactive[0]}_gripperA'] = .0375
                    for geometry in xrdf_data['geometry'].values():
                        geometry.get('spheres', {}).pop(frame, None)
                    ignore = xrdf_data.get('self_collision', {}).get('ignore', {})
                    ignore.pop(frame, None)
                    for ignored in ignore.values():
                        while frame in ignored:
                            ignored.remove(frame)
                filename = 't701_held_carton.xrdf' if mode == 'held' else f't701_carton_{mode}.xrdf'
                xrdf_path = self.events.parent / filename
                xrdf_path.write_text(json.dumps(xrdf_data))
            if world_grippers:
                if mode.endswith(('_released','_pick')):
                    owner=mode.split('_')[0]
                    xrdf_data['default_joint_positions'][f'A_{owner[0]}_gripperA']=.021 if mode.endswith('_released') else .025
                for link,spheres in self.dense_grippers.items():
                    xrdf_data['geometry']['world']['spheres'][link]=spheres
                if mode.endswith('_carry'):
                    # Free-transfer envelope covers both supported object sizes
                    # and the 12/20mm object-relative TCP contact heights.
                    # Near support contact, the exact payload mesh guard is used.
                    owner=mode.split('_')[0];dimensions=np.array([.050,.045,.094])
                    if tcp_from_payload is not None:
                        dimensions=np.asarray(payload_size)
                    cells=np.ceil(dimensions/(.004 if tcp_from_payload is None else .008)).astype(int);cell=dimensions/cells
                    axes=[np.linspace(-dimensions[i]/2+cell[i]/2,dimensions[i]/2-cell[i]/2,cells[i]) for i in range(3)]
                    centers=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
                    if tcp_from_payload is None:
                        centers[:,0]+=.008
                    else:
                        centers=centers@local[:3,:3].T+local[:3,3]
                    radius=float(np.linalg.norm(cell)/2+.0002)
                    xrdf_data['geometry']['world']['spheres'][owner+'_payload']=[{'center':p.tolist(),'radius':radius} for p in centers]
                xrdf_path=self.events.parent/f't701_world_grippers_{mode}.xrdf'
                # JSON is valid YAML; the native XRDF reader accepts it while
                # avoiding slow Python YAML emission for dense CAD covers.
                xrdf_path.write_text(json.dumps(xrdf_data))
            robot = c.load_robot_from_file(str(xrdf_path), str(ASSETS / 't701.urdf'))
            world = c.create_world()
            view = world.add_world_view()
            config = c.create_default_trajectory_optimizer_config(robot, 'left_tcp', view)
            for key,value in self.configuration['parameters'].items():
                if not config.set_param(key,value):
                    raise ValueError('Unsupported cuMotion parameter: '+key)
            optimizer = c.create_trajectory_optimizer(config)
            model = {'robot': robot, 'world': world, 'view': view, 'optimizer': optimizer, 'obstacles': [],
                     'xrdf_data':xrdf_data}
            self.models[mode] = model
            start = robot.default_cspace_configuration()
            target = np.array(start).copy()
            target[0] += .001
            began = time.perf_counter()
            result = optimizer.plan_to_cspace_target(start, c.TrajectoryOptimizer.CSpaceTarget(target))
            self.warmup.append({'mode': mode, 'seconds': time.perf_counter()-began, 'status': str(result.status())})
            if result.status() != c.TrajectoryOptimizer.Results.Status.SUCCESS:
                raise RuntimeError('cuMotion warmup failed: ' + str(result.status()))
        print(json.dumps({'warmup': self.warmup}), flush=True)
        self.urdf_text=(ASSETS/'t701.urdf').read_text(encoding='utf-8-sig')
        if esdf_path is not None:self.set_esdf(esdf_path)

    def set_esdf(self,path):
        from t701_pick.native_esdf import NativeEsdf
        self.esdf=NativeEsdf(path)
        for model in self.models.values():
            if model.get('esdf_handle') is not None:model['world'].remove_obstacle(model['esdf_handle'])
            model['esdf_handle']=self.esdf.attach(model['world']);model['view'].update()

    def request(self, request):
        if request['op'] == 'hello':
            return {'backend': 'nvidia_cumotion_standalone', 'version': c.__version__, 'cuda': '13.0',
                    'platform': 'Windows x86_64', 'ros_required': False, 'warmup': self.warmup,
                    'optimizer_configuration': self.configuration,
                    'native_joint_corridor_forwarding': True,
                    'world_grippers':self.world_grippers,'esdf':self.esdf.metadata if self.esdf else None,
                    'world_gripper_geometry_sha256':self.dense_gripper_sha256,
                    'world_wrist_geometry_sha256':self.dense_wrist_sha256,
                    'failed_native_plan_retry':{'enabled':self.world_grippers,'num_seeds':16,'initial_iterations':64},
                    'world_carried_envelope_free_transfer':self.carry_info if self.world_grippers else None,
                    'robot': json.loads((ASSETS/'manifest.json').read_text())}
        if request['op'] != 'plan':
            raise ValueError('Unknown operation')
        with self.lock:
            payloads = request['attached_payloads']
            mode = 'held' if payloads else 'open'
            if len(payloads) == 1 and self.single_payloads:
                owner = payloads[0].split('_')[0]
                if owner not in ('left', 'right'):
                    raise ValueError('Single payload name must identify its owning arm')
                mode = owner+'_held'
            elif payloads and len(payloads) != 2:
                raise ValueError('This task model requires zero or two held objects')
            if self.world_grippers and len(payloads)==1 and '_transfer' in request.get('id',''):
                mode=owner+'_carry'
            if not payloads and self.world_grippers:
                released=[s for s,gap in request.get('gripper_openings',{}).items() if gap<.06]
                if len(released)>1:raise ValueError('Park must reopen each gripper before the next pickup')
                if released:
                    side=released[0];mode=side+('_pick' if request['gripper_openings'][side]>.045 else '_released')
            model = self.models[mode]
            for handle in model['obstacles']:
                model['world'].remove_obstacle(handle)
            model['obstacles'] = []
            for item in request['obstacles']:
                obstacle = c.create_obstacle(c.Obstacle.Type.CUBOID)
                obstacle.set_attribute(c.Obstacle.Attribute.SIDE_LENGTHS, np.array(item['size'], dtype=float))
                pose = c.Pose3(c.Rotation3.from_matrix(np.asarray(item['rotation'])), np.array(item['position']))
                model['obstacles'].append(model['world'].add_obstacle(obstacle, pose))
            model['view'].update()
            start, target = (np.asarray(request[key], dtype=float) for key in ('start', 'target'))
            if start.shape != (14,) or target.shape != (14,) or not np.all(np.isfinite(np.r_[start, target])):
                raise ValueError('Expected finite 14-axis states')
            began = time.perf_counter()
            attempts=1
            bounded_replan=False
            retry_reason=None;retry_parameters=None
            lower=np.array(request.get('position_lower',np.minimum(start,target)-.02),dtype=float)
            upper=np.array(request.get('position_upper',np.maximum(start,target)+.02),dtype=float)
            if lower.shape!=(14,) or upper.shape!=(14,) or not np.all(np.isfinite(np.r_[lower,upper])):
                raise ValueError('Invalid native position bounds')
            # Constrain both the moving arm and its stationary peer in the
            # optimizer itself. A successful unbounded solve can still take
            # a very long detour or move the wrong arm.
            bounded_first = bool(request.get('bounded_first', False))
            optimizer = model['optimizer']
            if bounded_first:
                description, optimizer = constrained_optimizer(
                    self.urdf_text, model['xrdf_data'], self.configuration['parameters'],
                    model['view'], start, lower, upper)
            result = optimizer.plan_to_cspace_target(start, c.TrajectoryOptimizer.CSpaceTarget(target))
            success = result.status() == c.TrajectoryOptimizer.Results.Status.SUCCESS
            def sample(solution):
                tr=solution.trajectory();domain=tr.domain()
                values=np.array([tr.eval(float(t)) for t in np.linspace(domain.lower,domain.upper,65)])
                # Native float32 endpoint representation is checked, then replaced
                # with the exact requested endpoints before path validation.
                if max(np.max(np.abs(values[0]-start)),np.max(np.abs(values[-1]-target)))>1e-4:
                    raise RuntimeError('cuMotion endpoint error exceeded 0.1 mrad')
                values[0],values[-1]=start,target
                # A float32 representation of a limit (e.g. 3.14) may lie
                # outside its exact double value. Restore only half-ULP
                # quantization error; meaningful excursions still replan/fail.
                for limit,below in ((lower,True),(upper,False)):
                    rounding=np.abs(np.spacing(limit.astype(np.float32)).astype(float))*.5001
                    excess=limit-values if below else values-limit
                    mask=(excess>0)&(excess<=rounding)
                    values=np.where(mask,limit,values)
                return values
            raw=sample(result) if success else None
            # The original bridge checked MoveIt path bounds only after GPU
            # optimization. Transfer those exact bounds to a native model and
            # re-solve when the cached candidate leaves the permitted corridor.
            # This is cuMotion again, never clipping or another planner.
            if not bounded_first and ((success and (np.any(raw<lower-1e-8) or np.any(raw>upper+1e-8))) or (not success and self.world_grippers)):
                bounded_replan=True
                retry_reason='position_corridor' if success else 'initial_solver_failure'
                retry_parameters={**self.configuration['parameters'],**self.configuration['bounded_retry_parameters']}
                if not success:
                    retry_parameters.update({'trajopt/num_seeds':16,'trajopt/lbfgs/initial_iterations':64})
                description,optimizer=constrained_optimizer(self.urdf_text,model['xrdf_data'],
                    retry_parameters,model['view'],start,lower,upper)
                result=optimizer.plan_to_cspace_target(start,c.TrajectoryOptimizer.CSpaceTarget(target))
                attempts+=1
                success=result.status()==c.TrajectoryOptimizer.Results.Status.SUCCESS
                raw=sample(result) if success else None
            if success and (np.any(raw<lower-1e-7) or np.any(raw>upper+1e-7)):
                success=False
            record = {'id': request.get('id'), 'mode': mode, 'success': success,
                      'backend_compute_s':time.perf_counter()-began,'status':str(result.status()),
                      'native_attempts':attempts,'bounded_replan':bounded_replan,
                      'bounded_first':bounded_first,
                      'joint_margin_rad':self.configuration['sorting_motion']['joint_margin_rad'] if bounded_first else None,
                      'num_seeds':(retry_parameters or self.configuration['parameters'])['trajopt/num_seeds'],
                      'initial_iterations':(retry_parameters or self.configuration['parameters'])['trajopt/lbfgs/initial_iterations'],
                      'retry_reason':retry_reason,'retry_parameters':retry_parameters,
                      'maximum_bound_excess_rad':float(max(np.max(lower-raw),np.max(raw-upper))) if raw is not None else None,
                      'joint_corridor_checked':True,
                      'nvblox_esdf_sha256':self.esdf.metadata['sha256'] if self.esdf else None}
            with self.events.open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            if bounded_replan:
                with (self.events.parent/'bounded-replans.jsonl').open('a') as stream:
                    stream.write(json.dumps({'request':request,'result':record})+'\n')
            if not success:
                return {**record, 'path': []}
            trajectory = result.trajectory()
            domain = trajectory.domain()
            path = raw
            # Benchmark geometry with the same task phase timing as OMPL; avoid
            # imposing the native optimizer's stop/start timing at every 4 mm IK interval.
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            if arc[-1] > 1e-12 and not self.world_grippers:
                desired = np.linspace(0., arc[-1], 17)
                path = np.column_stack([np.interp(desired, arc, path[:, i]) for i in range(14)])
            error = max(np.max(np.abs(path[0]-start)), np.max(np.abs(path[-1]-target)))
            if error > 1e-4:
                raise RuntimeError('cuMotion endpoint error exceeded 0.1 mrad')
            # Remove float32 endpoint roundoff before exact MoveIt constraint checks.
            path[0], path[-1] = start, target
            return {**record, 'path': path.tolist(), 'duration_s': domain.span(), 'endpoint_roundoff_rad': float(error)}

