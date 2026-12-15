"""Isaac Sim physical two-carton stacking with measured support alignment.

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
p.add_argument('--yaw', type=float, nargs=2, default=[20., 15.])
p.add_argument('--output', type=Path, default=ROOT/'outputs/snack-stacking/trial-01')
p.add_argument('--depth-source', choices=['stereo', 'rgbd'], default='stereo')
p.add_argument('--top', choices=['oreo','chips'], default='oreo')
p.add_argument('--top-xy',type=float,nargs=2,default=[.365,.21])
p.add_argument('--bottom-xy',type=float,nargs=2,default=[.30,.30])
p.add_argument('--random-layout',action='store_true',help='Sample both XY positions and yaws reproducibly from --seed')
p.add_argument('--sdk-port', type=int, default=18712)
a = p.parse_args()
if a.random_layout:
    from t701_pick.stack_randomization import sample_stack_layout
    scene_configuration=sample_stack_layout(a.seed,a.top)
    a.top_xy=scene_configuration['top_xy'];a.bottom_xy=scene_configuration['bottom_xy'];a.yaw=scene_configuration['yaw_degrees']
else:
    scene_configuration={'randomized':False,'seed':a.seed,'top_xy':a.top_xy,'bottom_xy':a.bottom_xy,'yaw_degrees':a.yaw}
a.output = a.output.resolve()
if a.output.exists():
    raise FileExistsError('Keep every attempt; use a new output folder: '+str(a.output))
a.output.mkdir(parents=True)
source_paths = ['scripts/run_snack_stacking.py', 't701_pick/stack_randomization.py', 't701_pick/stack_plan.py', 't701_pick/stack_evaluation.py', 't701_pick/cumotion_core.py', 'scripts/run_snack_foundation.py',
                'scripts/run_t701_graspgenx.py', 't701_pick/snack_plan.py',
                't701_pick/mesh_validation.py', 't701_pick/snack_segmentation.py',
                't701_pick/grounded.py', 'scripts/run_grounded_sam2.py', 'config/grounded_sam2.json',
                't701_pick/direct_cumotion.py', 't701_pick/sdk_client.py', 't701_pick/sdk_offline.py']
source_sha = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_paths}
report = {'status': 'running', 'seed': a.seed, 'yaw_degrees': a.yaw,
          'depth_source': a.depth_source, 'objects': {}, 'pipeline_source_sha256': source_sha,
          'task':'physical_carton_stacking','top_object':a.top,'bottom_object':'chips' if a.top=='oreo' else 'oreo',
          'physical_attachment':False,'perception_uses_ground_truth':False,
          'initial_scene_configuration':scene_configuration}
def save():
    (a.output/'stacking_report.json').write_text(json.dumps(report, indent=2))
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
    from t701_pick.snack_plan import select_grasp
    from t701_pick.stack_plan import StackMotion, stack_destination
    from t701_pick.stack_evaluation import evaluate_stack
    from t701_pick.direct_cumotion import DirectCuMotion
    from t701_pick.dual_plan import SIDES
    from isaacsim.core.simulation_manager import SimulationManager
    (stage, objects, destinations, _, _, k, optical, robot, indices, fingers,
     initial_q, command, set_command, timeline, _) = scene.setup_scene()
    clutter_paths = [prim.GetPath() for prim in stage.Traverse()
                     if prim.GetName().endswith('_clutter_cube') or prim.GetName() in ('leftPlace','rightPlace')]
    for path in clutter_paths:
        stage.RemovePrim(path)
    # Existing target assets remain actual textured cartons, with randomized yaw.
    for side, yaw in zip(SIDES, a.yaw):
        q = Rotation.from_euler('z', yaw, degrees=True).as_quat()
        position = objects[side].get_world_poses()[0].numpy()
        name = 'oreo' if side == 'left' else 'chips'
        position[:, :2] = a.top_xy if name == a.top else a.bottom_xy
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
    cameras = {'overview': overview, 'head': head, 'left_d405': wrists['left'], 'right_d405': wrists['right']}
    for item in plates:
        item['static'] = True
    streams = {}
    import shutil
    executable = shutil.which('ffmpeg')
    if not executable:
        raise RuntimeError('FFmpeg required')
    video_path = a.output/'t701_snack_stacking.mp4'
    video_log = (a.output/'video.log').open('w')
    video = subprocess.Popen([executable, '-y', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
        '-pixel_format', 'rgb24', '-video_size', '1920x1080', '-framerate', '15', '-i', 'pipe:0',
        '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(video_path)], stdin=subprocess.PIPE, stderr=video_log,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    last_video = -1.
    phase = 'camera warmup'
    vision_poses = {}; selected = {}; candidates = None; target_object = None; selected_depth = None
    from PIL import ImageFont
    title_font=ImageFont.truetype('C:/Windows/Fonts/msjh.ttc',28)
    label_font=ImageFont.truetype('C:/Windows/Fonts/msjh.ttc',21)
    def frame(camera, annotator='rgb'):
        value, _ = camera.get_data(annotator)
        if value is None: raise RuntimeError('Missing '+annotator+' camera sample')
        return value.numpy()
    def project_points(points, intrinsic, camera_pose):
        pt=(np.linalg.inv(camera_pose)@np.c_[points,np.ones(len(points))].T).T[:,:3]
        uv=(intrinsic@pt.T).T
        return uv[:,:2]/uv[:,2:]
    from t701_pick.geometry import optical_pose
    overview_pose=optical_pose([1.25,-.85,1.05],[.18,0,.30])
    def annotated(camera_name,camera):
        rgb=frame(camera)[...,:3].copy()
        if camera_name=='head' and phase=='perception_stereo' and selected_depth is not None:
            z=selected_depth;t=np.clip(np.nan_to_num((z-.60)/.55),0,1)
            color=np.stack([np.clip(1.5-np.abs(4*t-c),0,1) for c in (3,2,1)],axis=-1)*255
            rgb=np.where((z>0)[...,None],rgb*.40+color*.60,rgb).astype(np.uint8)
        im=Image.fromarray(rgb)
        if camera_name not in ('overview','head'):return im
        intrinsic=k if camera_name=='head' else np.array([[600,0,400],[0,600,300],[0,0,1.]])
        cp=optical if camera_name=='head' else overview_pose;d=ImageDraw.Draw(im)
        def draw_pose(pose,color,label):
            pts=np.array([[x,y,z,1] for x in (-.045,.045) for y in (-.0187,.0187) for z in (-.016,.016)])
            uv=project_points((pose@pts.T).T[:,:3],intrinsic,cp)
            for i in range(8):
                for j in range(i+1,8):
                    if (i^j).bit_count()==1:d.line([tuple(uv[i]),tuple(uv[j])],fill=color,width=2)
            axes=np.array([[0,0,0,1],[.05,0,0,1],[0,.05,0,1],[0,0,.05,1]])
            q=project_points((pose@axes.T).T[:,:3],intrinsic,cp)
            for n,c in enumerate(((250,70,60),(100,230,30),(40,140,255)),1):d.line([tuple(q[0]),tuple(q[n])],fill=c,width=2)
            d.text(tuple(np.mean(uv,axis=0)+[10,-30]),label,font=label_font,fill=color,stroke_width=1,stroke_fill='black')
        moving=phase not in ('camera warmup','camera observations captured','perception_stereo','perception_pose','perception_grasp_candidates','perception_grasp_selected','native cuMotion planning','pick_approach','pick_descend')
        for name,pose in vision_poses.items():
            if name!=a.top or not moving:draw_pose(pose,(118,220,20),name.upper())
        if candidates and phase in ('perception_grasp_candidates','perception_grasp_selected'):
            obj=candidates['objects'][a.top]
            for idx in np.argsort(obj['scores'])[::-1][:10]:
                tcp=np.array(obj['world_from_tcp'][idx]);local=np.array([[-.04,-.0375,0,1],[.018,-.0375,0,1],[-.04,.0375,0,1],[.018,.0375,0,1]])
                u=project_points((tcp@local.T).T[:,:3],intrinsic,cp)
                for i,j in ((0,1),(2,3),(0,2)):d.line([tuple(u[i]),tuple(u[j])],fill=(90,155,190),width=1)
        if a.top in selected and not moving:
            tcp=selected[a.top];u=project_points(np.array([tcp[:3,3],tcp[:3,3]-.06*tcp[:3,0]]),intrinsic,cp)
            d.line([tuple(u[0]),tuple(u[1])],fill=(255,190,20),width=4)
            x,y=u[0];d.ellipse((x-4,y-4,x+4,y+4),outline=(255,190,20),width=2)
        if target_object is not None:draw_pose(target_object,(40,190,255),'STACK TARGET')
        return im
    def record(force=False):
        global last_video
        now=SimulationManager.get_simulation_time()
        if not force and now-last_video<1/15-.0001:return
        canvas=Image.new('RGB',(1920,1080),(17,22,28));d=ImageDraw.Draw(canvas)
        d.text((24,12),'T701  Physical carton stacking  /  '+a.top+' on '+report['bottom_object'],font=title_font,fill='white')
        d.text((24,53),f'{now:.2f}s  {phase}',font=label_font,fill=(118,220,30))
        main='head' if phase in ('perception_stereo','perception_pose') else 'overview'
        names=[main]+(['overview','left_d405','right_d405'] if main=='head' else ['head','left_d405','right_d405'])
        for i,name in enumerate(names):
            x,y,w,h=(24,100,1264,948) if i==0 else (1310,100+(i-1)*325,421,316)
            canvas.paste(annotated(name,cameras[name]).resize((w,h)),(x,y))
            d.rectangle((x,y,x+w,y+32),fill=(17,22,28));d.text((x+8,y+2),name.upper(),font=label_font,fill='white')
        video.stdin.write(np.asarray(canvas).tobytes());last_video=now
    def step(count=1, recording=True):
        for _ in range(count):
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
    phase='perception_stereo'
    step(120)
    segmentation = segment_snacks(rgb, selected_depth, k, optical, folder=capture)
    report['perception'] = 'Grounding DINO + SAM 2.1'
    for name, found in segmentation.items():
        Image.fromarray(found['mask'].astype(np.uint8)*255).save(capture/(name+'_mask.png'))
    infer('run_snack_foundation.py', ['pose', '--repo', linux(ROOT/'external/FoundationPose'),
        '--capture', linux(capture), '--depth', linux(capture/'selected_depth.npy'),
        '--mask', linux(capture/'oreo_mask.png'), '--mask', linux(capture/'chips_mask.png'),
        '--output', linux(a.output/'pose')], 'pose.log')
    early_pose=json.loads((a.output/'pose/report.json').read_text())
    vision_poses={n:optical@np.asarray(v['optical_from_object']) for n,v in early_pose['objects'].items()}
    phase='perception_pose'
    step(90)
    infer('run_t701_graspgenx.py', ['--capture', linux(capture), '--poses', linux(a.output/'pose/report.json'),
        '--checkpoint-root', runtime+'/graspgenx_checkpoints', '--gripper', linux(ROOT/'config/t701_graspgenx.json'),
        '--output', linux(a.output/'graspgenx')], 'graspgenx.log')
    poses = json.loads((a.output/'pose/report.json').read_text())
    candidates = json.loads((a.output/'graspgenx/grasps.json').read_text())
    phase='perception_grasp_candidates'
    step(60)
    top=a.top;bottom=report['bottom_object'];actors={'oreo':objects['left'],'chips':objects['right']}
    object_poses={n: optical@np.asarray(v['optical_from_object']) for n,v in poses['objects'].items()}
    owners=dict.fromkeys(object_poses,'left')
    report['current_stage']='sdk_grasp_selection';save()
    grasp,selection=select_grasp(candidates['objects'][top],object_poses[top],arm=scene.arms['left'],initial_q=initial_q['left'])
    selected[top]=grasp
    target_object=stack_destination(object_poses[bottom],object_poses[top])
    for n in (top,bottom):
        report['objects'][n]={'role':'top' if n==top else 'bottom','world_from_object':object_poses[n].tolist()}
    report['objects'][top].update(arm='left',world_from_tcp=grasp.tolist(),grasp_selection=selection,
                                desired_world_from_object=target_object.tolist())
    phase='perception_grasp_selected';step(90)
    planner=DirectCuMotion(a.output,table=scene.table,payload_size=(.09,.0374,.032),single_payloads=True,
                          free_space_phases=('pick_approach','stack_transfer','stack_retreat','park'))
    motion=StackMotion(scene.arms,planner,initial_q,dict.fromkeys(SIDES,.075),object_poses,owners,scene.table)
    trace=[];runtime_checks=0;last_guard=-1.;lifted=False
    def execute(segment):
        global phase,last_guard,runtime_checks
        phase=segment.phase;report['current_stage']=phase;save()
        print('T701_STACK '+json.dumps({'phase':phase,'status':'executing'}),flush=True)
        began=SimulationManager.get_simulation_time()
        while True:
            alpha=min(1.,(SimulationManager.get_simulation_time()-began)/segment.seconds)
            set_command(segment.state(alpha));step();now=SimulationManager.get_simulation_time()
            if now-last_guard>=.10:
                from t701_pick.dual_plan import state_of
                measured=robot.get_dof_positions().numpy().reshape(-1)
                live_q={s:measured[indices[s]].tolist() for s in SIDES}
                live_gaps={s:float(measured[fingers[s][0]]-measured[fingers[s][1]]) for s in SIDES}
                states=[state_of(live_q,live_gaps),segment.state(min(1.,alpha+.10/segment.seconds))]
                check=scene.arms['right'].request('mesh_collision',states=states,table=scene.table,objects=segment.objects)
                runtime_checks+=1
                if not check['safe']:raise RuntimeError('Runtime mesh guard stopped '+phase+': '+str(check))
                last_guard=now
            trace.append([now,*command.tolist()])
            if alpha>=1:break
        step(30)
        folder=a.output/'phase_observations'/phase;folder.mkdir(parents=True)
        for name,camera in cameras.items():Image.fromarray(frame(camera)[...,:3]).save(folder/(name+'.png'))
        for s in SIDES:np.save(folder/(s+'_d405_depth_m.npy'),frame(wrists[s],'distance_to_image_plane').squeeze())
    for kind in ('approach','descend','close','lift','transfer','lower','release','retreat'):
        prefix='pick_' if kind in ('approach','descend','close','lift') else 'stack_'
        seg=motion.phase(prefix+kind,kind,top,grasp,target_object,pregrasp_q=selection['pregrasp_q'])
        execute(seg)
        if kind=='lift':
            lifted=bool(actors[top].get_world_poses()[0].numpy()[0,2]>.176)
            report['physical_lifted']=lifted;save()
            if not lifted:raise RuntimeError('Physical friction grasp failed to lift the top carton')
        if kind=='release':step(90)
    object_poses[top]=target_object.copy()
    execute(motion.park('park','left',initial_q))
    phase='release stability / 3 seconds';step(120)
    history={'bottom':[],'top':[]}
    for i in range(180):
        step()
        if i%6==0:
            for key,name in [('bottom',bottom),('top',top)]:history[key].append(actors[name].get_world_poses()[0].numpy()[0].tolist())
    def actor_pose(actor):
        p,q=actor.get_world_poses();quat=q.numpy()[0];m=np.eye(4)
        m[:3,:3]=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix();m[:3,3]=p.numpy()[0];return m
    initial_bottom=np.asarray(truth['left' if bottom=='oreo' else 'right']['position'])
    evaluation=evaluate_stack(actor_pose(actors[bottom]),actor_pose(actors[top]),history,initial_bottom,lifted=lifted)
    report.update(status='passed' if evaluation['passed'] else 'failed',evaluation=evaluation,
                  runtime_mesh_checks=runtime_checks,stability_history=history)
    np.savez_compressed(a.output/'joint_targets.npz',trace=trace,dof_names=robot.dof_names)
    phase=report['status'].upper();save();step(120)
    stage.Export(str(a.output/'scene.usda'))
except BaseException as error:
    report.update(status='failed', error=str(error), traceback=traceback.format_exc())
    print(traceback.format_exc(), flush=True)
finally:
    if 'motion' in globals():
        report['placement_ik_recoveries']=motion.ik_recoveries
    if planner:
        (a.output/'direct_plans.json').write_text(json.dumps(planner.plans))
        report['planning'] = {'phases': len(planner.plans),
            'native_calls': sum(len(e['plans']) for e in planner.plans),
            'successful_native_calls': sum(p['error_code']==1 for e in planner.plans for p in e['plans'])}
        planner.close()
    if video:
        video.stdin.close()
        video.wait(timeout=60)
        report['video'] = str(video_path)
    save()
    for arm in scene.arms.values():
        arm.close()
    app.close()
