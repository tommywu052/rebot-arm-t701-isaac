"""Isaac Sim closed loop: RGB classification -> Stereo -> Pose -> GraspGenX -> cuMotion.

Simulation only. USD object truth is used solely by the result evaluator.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser()
p.add_argument('--headless', action='store_true')
p.add_argument('--seed', type=int, default=20261213)
p.add_argument('--yaw', type=float, nargs=2, default=[20., -25.])
p.add_argument('--output', type=Path, default=ROOT/'outputs/snack-sorting/trial-01')
p.add_argument('--depth-source', choices=['stereo', 'rgbd'], default='stereo')
p.add_argument('--sdk-port', type=int, default=18712)
p.add_argument('--dive-source', choices=('qwendive', 'lv-skydive'))
a = p.parse_args()
a.output = a.output.resolve()
a.output.mkdir(parents=True, exist_ok=True)
source_paths = ['scripts/run_snack_sorting.py', 'scripts/run_snack_foundation.py',
                'scripts/run_t701_graspgenx.py', 't701_pick/snack_plan.py',
                't701_pick/mesh_validation.py', 't701_pick/snack_segmentation.py',
                't701_pick/grounded.py', 'scripts/run_grounded_sam2.py', 'config/grounded_sam2.json',
                't701_pick/direct_cumotion.py', 't701_pick/sdk_client.py', 't701_pick/sdk_offline.py']
dive = None
if a.dive_source:
    from t701_dive.isaac_task import IsaacCuMotion, IsaacTask
    dive = IsaacTask(a.output, a.dive_source, a.output.name)
    source_paths += ['t701_dive/'+x+'.py' for x in ('isaac_task', 'providers', 'model')]
source_sha = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_paths}
report = {'status': 'running', 'seed': a.seed, 'yaw_degrees': a.yaw,
          'depth_source': a.depth_source, 'objects': {}, 'pipeline_source_sha256': source_sha}
if dive:
    report['dive'] = dive.info

def save():
    (a.output/'sorting_report.json').write_text(json.dumps(report, indent=2))
save()
os.environ['T701_SDK_PORT'] = str(a.sdk_port)
sys.argv = ['run_dual_isaac.py', '--scene', 'snack-boxes', '--gr00t-mode', 'expert',
            '--planner', 'direct', '--planning-pipeline', 'cumotion', '--seed', str(a.seed),
            '--output', str(a.output/'scene-setup')]+(['--headless'] if a.headless else [])
spec = importlib.util.spec_from_file_location('t701_scene', ROOT/'scripts/run_dual_isaac.py')
scene = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scene)
app = scene.app
video = planner = None
try:
    import numpy as np
    from PIL import Image, ImageDraw
    from pxr import Gf, UsdGeom
    from scipy.spatial.transform import Rotation
    from t701_pick.isaac_scene import sensor, wrist_sensor, box
    from t701_pick.snack_segmentation import segment_snacks
    from t701_pick.snack_plan import select_grasp, build_sort_plan
    from t701_pick.direct_cumotion import DirectCuMotion
    from t701_pick.dual_plan import SIDES
    from isaacsim.core.simulation_manager import SimulationManager
    (stage, objects, destinations, _, _, k, optical, robot, indices, fingers,
     initial_q, command, set_command, timeline, _) = scene.setup_scene()
    if dive:
        dive.setup(scene.arms, robot, indices, fingers)
    clutter_paths = [prim.GetPath() for prim in stage.Traverse() if prim.GetName().endswith('_clutter_cube')]
    for path in clutter_paths:
        stage.RemovePrim(path)
    # Existing target assets remain actual textured cartons, with randomized yaw.
    for side, yaw in zip(SIDES, a.yaw):
        q = Rotation.from_euler('z', yaw, degrees=True).as_quat()
        position = objects[side].get_world_poses()[0].numpy()
        position[:, 1] = np.sign(position[:, 1])*np.minimum(np.abs(position[:, 1]), .21)
        objects[side].set_world_poses(positions=position, orientations=[q[[3, 0, 1, 2]]])
    resolution = (720, 960)
    eye, target = np.array([.07, 0., .90]), np.array([.32, 0., .10])
    head, k, optical = sensor('/World/D435i/Left', eye, target, resolution, tick_rate=30.)
    shift = optical[:3, 0]*.05
    head_right, _, _ = sensor('/World/D435i/Right', eye+shift, target+shift, resolution, tick_rate=30.)
    overview, _, _ = sensor('/World/SortOverview', [1.25, -.85, 1.05], [.18, 0., .30], (600, 800))
    bodies = {prim.GetName(): prim for prim in stage.Traverse()}
    wrists = {s: wrist_sensor(stage, bodies[s[0]+'_joint7_link'], (480, 640), 30., depth=True) for s in SIDES}
    plates = []
    for side, color in zip(SIDES, ([.85, .67, .10], [.12, .65, .30])):
        center = destinations[side].copy()
        center[2] = .102
        tray = box(stage, '/World/'+side+'Plate', center, [.17, .17, .004], color)
        from pxr import UsdPhysics, UsdShade
        from t701_pick.isaac_scene import material
        UsdPhysics.CollisionAPI.Apply(tray.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(tray.GetPrim()).Bind(material(stage, '/World/'+side+'PlateMat', color))
        destinations[side][2] = .120
        # Conservative thin cuboid around the plate base for planner validation.
        plates.append({'name': side+'_plate_base', 'position': center.tolist(), 'size': [.17, .17, .004]})
        for j in range(4):
            angle = j*2*np.pi/4
            pos = center+np.array([.085*np.cos(angle), .085*np.sin(angle), .006])
            rim = box(stage, f'/World/{side}PlateRim{j}', pos, [.17, .004, .012], color)
            UsdGeom.XformCommonAPI(rim).SetRotate(Gf.Vec3f(0, 0, float(np.rad2deg(angle)+90)))
            plates.append({'name': f'{side}_plate_rim{j}', 'position': pos.tolist(),
                           'size': [.17, .004, .012],
                           'rotation': Rotation.from_euler('z', angle+np.pi/2).as_matrix().tolist()})
    cameras = {'overview': overview, 'head': head, 'left_d405': wrists['left'], 'right_d405': wrists['right']}
    for item in plates:
        item['static'] = True
    streams = {}
    import shutil
    executable = shutil.which('ffmpeg')
    if not executable:
        raise RuntimeError('FFmpeg required')
    video_path = a.output/'t701_snack_sorting.mp4'
    video_log = (a.output/'video.log').open('w')
    video = subprocess.Popen([executable, '-y', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
        '-pixel_format', 'rgb24', '-video_size', '1280x1020', '-framerate', '15', '-i', 'pipe:0',
        '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(video_path)], stdin=subprocess.PIPE, stderr=video_log,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    last_video = -1.
    phase = 'camera warmup'
    def frame(camera, annotator='rgb'):
        value, _ = camera.get_data(annotator)
        if value is None:
            raise RuntimeError('Missing '+annotator+' camera sample')
        return value.numpy()
    def record(force=False):
        global last_video
        now = SimulationManager.get_simulation_time()
        if not force and now-last_video < 1/15-.0001:
            return
        canvas = Image.new('RGB', (1280, 1020), (20, 25, 34))
        draw = ImageDraw.Draw(canvas)
        for index, (name, camera) in enumerate(cameras.items()):
            x, y = (index%2)*640, 60+(index//2)*480
            canvas.paste(Image.fromarray(frame(camera)[..., :3]).resize((640, 480)), (x, y))
            draw.rectangle((x, y, x+640, y+27), fill=(20, 25, 34))
            draw.text((x+8, y+4), name.upper(), fill='white', font_size=18)
        draw.text((12, 8), 'T701 | FoundationStereo + FoundationPose + GraspGen-X + cuMotion', fill='white', font_size=20)
        draw.text((12, 34), f'{now:.2f}s | {phase} | Oreo -> yellow plate | Chips -> green plate', fill=(126, 220, 180), font_size=17)
        video.stdin.write(np.asarray(canvas).tobytes())
        last_video = now
    def step(count=1, recording=True):
        for _ in range(count):
            if dive:
                dive.check()
            robot.set_dof_position_targets(command)
            app.update()
            if recording:
                record()
    step(90, recording=False)
    capture = a.output/'capture'
    capture.mkdir(exist_ok=True)
    rgb, depth = frame(head)[..., :3], frame(head, 'distance_to_image_plane').squeeze()
    np.savez_compressed(capture/'observation.npz', rgb=rgb, right_rgb=frame(head_right)[..., :3],
                        depth_m=depth, K=k, world_from_optical=optical, baseline_m=.05)
    Image.fromarray(rgb).save(capture/'left.png')
    Image.fromarray(frame(head_right)[..., :3]).save(capture/'right.png')
    for name, camera in cameras.items():
        Image.fromarray(frame(camera)[..., :3]).save(capture/(name+'.png'))
    for side in SIDES:
        np.save(capture/(side+'_d405_depth_m.npy'), frame(wrists[side], 'distance_to_image_plane').squeeze())
    report['camera_model'] = {'head': 'ideal rectified virtual D435i-like, nominal 50mm baseline',
                            'wrists': 'two ideal RGB-D D405-like cameras attached to joint7',
                            'hardware_calibrated': False}
    truth = {s: {'position': objects[s].get_world_poses()[0].numpy()[0].tolist(),
                 'quaternion_wxyz': objects[s].get_world_poses()[1].numpy()[0].tolist()} for s in SIDES}
    (a.output/'evaluation_ground_truth.json').write_text(json.dumps(truth, indent=2))
    cache = UsdGeom.XformCache()
    camera_transforms = {'head': optical.tolist()}
    for side in SIDES:
        wrist_path = str(bodies[side[0]+'_joint7_link'].GetPath())+'/WristCameraMount/Camera'
        usd_pose = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(wrist_path))).T
        optical_flip = np.diag([1., -1., -1., 1.])
        camera_transforms[side+'_d405'] = (usd_pose @ optical_flip).tolist()
    (capture/'camera_transforms.json').write_text(json.dumps(camera_transforms, indent=2))
    (capture/'calibration.json').write_text(json.dumps({
        'hardware_calibrated': False, 'capture_simulation_s': SimulationManager.get_simulation_time(),
        'head_left': {'K': k.tolist(), 'resolution_hw': list(resolution), 'world_from_optical': optical.tolist()},
        'head_right': {'K': k.tolist(), 'resolution_hw': list(resolution), 'baseline_m': .05},
        'wrists': {s: {'K': [[320, 0, 320], [0, 320, 240], [0, 0, 1]],
                       'resolution_hw': [480, 640], 'world_from_optical': camera_transforms[s+'_d405']}
                   for s in SIDES}, 'depth_unit': 'meters, optical Z',
        'limitations': 'ideal virtual pinhole sensors; RGB/left coincide; no device noise/IR projector'}, indent=2))
    phase = 'camera observations captured'
    step(30)
    project_wsl = subprocess.check_output(['wsl', '-d', 'Ubuntu-22.04', '--', 'wslpath', '-u', ROOT.as_posix()], text=True).strip()
    def linux(path):
        return project_wsl+'/'+Path(path).relative_to(ROOT).as_posix()
    wsl_home = subprocess.check_output(['wsl', '-d', 'Ubuntu-22.04', '--', 'printenv', 'HOME'], text=True).strip()
    runtime = wsl_home + '/t701-vision'
    def infer(script, arguments, logname):
        if dive:
            dive.stage(logname.removesuffix('.log'))
        report['current_stage'] = logname.removesuffix('.log')
        save()
        print('T701_SORT '+json.dumps({'stage': report['current_stage'], 'status': 'running'}), flush=True)
        with (a.output/logname).open('w') as log:
            subprocess.run(['wsl', '-d', 'Ubuntu-22.04', '--', 'env', 'XFORMERS_DISABLED=1',
                'CUDA_HOME=/usr/local/cuda-12.8', 'TORCH_CUDA_ARCH_LIST=12.0',
                'LD_LIBRARY_PATH=/usr/lib/wsl/lib',
                'PYTHONPATH='+runtime+'/addons:'+linux(ROOT/'external/FoundationPose/mycpp'), 'MAX_JOBS=8',
                runtime+'/.venv/bin/python', linux(ROOT/'scripts'/script), *arguments], stdout=log, stderr=subprocess.STDOUT, check=True)
    if a.depth_source == 'stereo':
        infer('run_snack_foundation.py', ['stereo', '--repo', linux(ROOT/'external/FoundationStereo'),
            '--capture', linux(capture), '--checkpoint', runtime+'/stereo-weights/23-51-11/model_best_bp2.pth',
            '--output', linux(a.output/'stereo')], 'stereo.log')
        selected_depth = np.load(a.output/'stereo/depth_m.npy')
    else:
        selected_depth = depth
    np.save(capture/'selected_depth.npy', selected_depth)
    if dive:
        dive.stage('segmentation')
    segmentation = segment_snacks(rgb, selected_depth, k, optical, folder=capture)
    report['perception'] = 'Grounding DINO + SAM 2.1'
    for name, found in segmentation.items():
        Image.fromarray(found['mask'].astype(np.uint8)*255).save(capture/(name+'_mask.png'))
    infer('run_snack_foundation.py', ['pose', '--repo', linux(ROOT/'external/FoundationPose'),
        '--capture', linux(capture), '--depth', linux(capture/'selected_depth.npy'),
        '--mask', linux(capture/'oreo_mask.png'), '--mask', linux(capture/'chips_mask.png'),
        '--output', linux(a.output/'pose')], 'pose.log')
    if dive:
        detected = dive.perceive(json.loads((a.output/'pose/report.json').read_text()), optical)
    infer('run_t701_graspgenx.py', ['--capture', linux(capture), '--poses', linux(a.output/'pose/report.json'),
        '--checkpoint-root', runtime+'/graspgenx_checkpoints', '--gripper', linux(ROOT/'config/t701_graspgenx.json'),
        '--output', linux(a.output/'graspgenx')], 'graspgenx.log')
    poses = json.loads((a.output/'pose/report.json').read_text())
    candidates = json.loads((a.output/'graspgenx/grasps.json').read_text())
    object_poses, grasp_tcp, routes, pregrasp_q = {}, {}, {}, {}
    for name in ('oreo', 'chips'):
        pose = (np.asarray(detected[name]['base_from_object']) if dive else
                optical @ np.asarray(poses['objects'][name]['optical_from_object']))
        side = 'left' if pose[1, 3] > 0 else 'right'
        target_side = 'left' if name == 'oreo' else 'right'
        routes[side] = destinations[target_side].copy()
        # Release above the plate, accounting for the estimated box tilt.
        # Preserve physical support clearance rather than intersecting the floor.
        routes[side][2] = .104 + np.abs(pose[2, :3]) @ np.array([.045, .0187, .016]) + .004
        object_poses[side] = pose
        grasp_tcp[side], selection = select_grasp(candidates['objects'][name], pose,
                                                 arm=scene.arms[side], initial_q=initial_q[side])
        pregrasp_q[side] = np.asarray(selection['pregrasp_q'])
        report['objects'][name] = {'arm': side, 'target_plate': target_side,
            'world_from_object': pose.tolist(), 'world_from_tcp': grasp_tcp[side].tolist(),
            'classification_score': segmentation[name]['score'], 'grasp_selection': selection}
    phase = 'native cuMotion planning'
    if dive:
        dive.stage('cumotion')
    save()
    planner = DirectCuMotion(a.output, table=scene.table, payload_size=(.09, .0374, .032),
                             free_space_phases=('approach', 'transfer', 'retreat'))
    planning_interface = IsaacCuMotion(planner) if dive else planner
    segments = build_sort_plan(scene.arms, initial_q, grasp_tcp, object_poses, routes, planning_interface, scene.table, plates,
                               pregrasp_q=pregrasp_q)
    report['planning'] = {'phases': len(segments), 'native_calls': sum(len(e['plans']) for e in planner.plans)}
    save()
    if dive:
        dive.plans(segments, planner)
    trace = []
    runtime_checks = 0
    last_guard = -1.
    lifted = dict.fromkeys(SIDES, False)
    for segment in segments:
        phase = segment.phase
        if dive:
            dive.begin(phase)
        report['current_stage'] = phase
        save()
        print('T701_SORT '+json.dumps({'phase': phase, 'status': 'executing'}), flush=True)
        began = SimulationManager.get_simulation_time()
        while True:
            alpha = min(1., (SimulationManager.get_simulation_time()-began)/segment.seconds)
            row = segment.state(alpha)
            set_command(dive.command(row) if dive else row)
            step()
            now = SimulationManager.get_simulation_time()
            if now-last_guard >= .10:
                from t701_pick.dual_plan import state_of
                measured = robot.get_dof_positions().numpy().reshape(-1)
                live_q = {s: measured[indices[s]].tolist() for s in SIDES}
                live_gaps = {s: float(measured[fingers[s][0]]-measured[fingers[s][1]]) for s in SIDES}
                states = [state_of(live_q, live_gaps), segment.state(min(1., alpha+.10/segment.seconds))]
                check = scene.arms['right'].request('mesh_collision', states=states, table=scene.table, objects=segment.objects)
                runtime_checks += 1
                if not check['safe']:
                    raise RuntimeError('Runtime mesh guard stopped '+phase+': '+str(check))
                if dive:
                    dq = robot.get_dof_velocities().numpy().reshape(-1)
                    def rgb_views():
                        yield 'scene', frame(head)[..., :3]
                        for s in SIDES:
                            yield s, frame(wrists[s])[..., :3]
                    dive.observe(now, live_q, live_gaps, {s: dq[indices[s]] for s in SIDES}, rgb_views)
                last_guard = now
            trace.append([SimulationManager.get_simulation_time(), *command.tolist()])
            if alpha >= 1:
                break
        step(20)
        phase_folder = a.output/'phase_observations'/phase
        phase_folder.mkdir(parents=True, exist_ok=True)
        for name, camera in cameras.items():
            Image.fromarray(frame(camera)[..., :3]).save(phase_folder/(name+'.png'))
        for side in SIDES:
            np.save(phase_folder/(side+'_d405_depth_m.npy'), frame(wrists[side], 'distance_to_image_plane').squeeze())
        if phase == 'approach':
            # The wrist cameras provide an independent pregrasp observation.
            checks = {}
            for side in SIDES:
                q_live = robot.get_dof_positions().numpy().reshape(-1)[indices[side]]
                tcp_live = scene.arms[side].fk(q_live)
                joint7 = tcp_live.copy()
                joint7[:3, 3] -= joint7[:3, :3] @ np.array([.180, 0, 0])
                from t701_pick.geometry import optical_pose
                world_wrist = joint7 @ optical_pose([.105, 0, .05], [.235, 0, 0])
                d = frame(wrists[side], 'distance_to_image_plane').squeeze()
                v, u = np.indices(d.shape)
                z = np.where(np.isfinite(d), d, 0.)
                points = np.stack(((u-320)*z/320, (v-240)*z/320, z), axis=-1)
                world = points @ world_wrist[:3, :3].T + world_wrist[:3, 3]
                pose = object_poses[side]
                local = (world-pose[:3, 3]) @ pose[:3, :3]
                support = (z > .02) & np.all(np.abs(local) < np.array([.045, .0187, .016])+.010, axis=-1)
                checks[side] = {'points_on_expected_object': int(support.sum()),
                                'world_from_optical': world_wrist.tolist()}
            report['wrist_pregrasp_observations'] = checks
            save()
            if any(row['points_on_expected_object'] < 25 for row in checks.values()):
                raise RuntimeError('Wrist RGB-D did not confirm both objects before descent: '+str(checks))
        if phase == 'lift':
            heights = {s: float(objects[s].get_world_poses()[0].numpy()[0, 2]) for s in SIDES}
            if dive:
                dive.lift(heights)
            lifted = {s: bool(heights[s] > .176) for s in SIDES}
            for row in report['objects'].values():
                row['lifted'] = lifted[row['arm']]
            save()
            if not all(lifted.values()):
                raise RuntimeError('Physical grasp failed to lift both objects: '+str(lifted))
    phase = 'settling and evaluating placement'
    if dive:
        dive.stage('settling')
    step(120)
    for name, row in report['objects'].items():
        side = row['arm']
        final_positions, final_rotations = objects[side].get_world_poses()
        final = final_positions.numpy()[0]
        wxyz = final_rotations.numpy()[0]
        rotation = Rotation.from_quat(wxyz[[1, 2, 3, 0]]).as_matrix()
        footprint_half = np.abs(rotation[:2]) @ np.array([.045, .0187, .016])
        target = routes[side]
        inside_plate = bool(np.all(np.abs(final[:2]-target[:2])+footprint_half <= .083))
        row.update(lifted=lifted[side], final_position_m=final.tolist(), target_position_m=target.tolist(),
                   final_quaternion_wxyz=wxyz.tolist(), inside_plate=inside_plate,
                   placement_error_m=float(np.linalg.norm(final[:2]-target[:2])),
                   placed=bool(inside_plate and np.linalg.norm(final[:2]-target[:2]) < .035 and abs(final[2]-target[2]) < .012))
    report['status'] = 'passed' if all(r['placed'] and r['lifted'] for r in report['objects'].values()) else 'failed'
    report['runtime_mesh_checks'] = runtime_checks
    stage.Export(str(a.output/'scene.usda'))
    np.savez_compressed(a.output/'joint_targets.npz', trace=trace, dof_names=robot.dof_names)
    phase = report['status'].upper()
    step(60)
    if dive:
        dive.stage('evaluated')
except BaseException as error:
    report.update(status='failed', error=str(error), traceback=traceback.format_exc())
    print(traceback.format_exc(), flush=True)
finally:
    if planner:
        (a.output/'direct_plans.json').write_text(json.dumps(planner.plans))
        report['planning'] = {'phases': len(planner.plans),
            'native_calls': sum(len(e['plans']) for e in planner.plans),
            'successful_native_calls': sum(p['error_code']==1 for e in planner.plans for p in e['plans'])}
        planner.close()
    if video:
        video.stdin.close()
        video.wait(timeout=60)
        if dive and video.returncode:
            report.update(status='failed', error='FFmpeg failed')
        report['video'] = str(video_path)
    save()
    for arm in scene.arms.values():
        arm.close()
    app.close()
