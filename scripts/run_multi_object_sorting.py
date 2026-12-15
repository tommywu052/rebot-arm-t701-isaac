"""Isaac Sim multi-object sorting with three cameras and optional live obstacle mapping.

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
p.add_argument('--output', type=Path, default=ROOT/'outputs/multi-object-sorting/attempt-01')
p.add_argument('--depth-source', choices=['stereo', 'rgbd'], default='stereo')
p.add_argument('--dynamic',action='store_true',help='Run live mapping and two simulation disturbances')
p.add_argument('--capture-only',action='store_true')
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
source_paths = ['scripts/run_multi_object_sorting.py', 'scripts/run_dual_isaac.py', 't701_pick/multi_sorting.py', 't701_pick/native_esdf.py', 'scripts/export_robot_geometry.py', 'scripts/run_nvblox_mapping.py', 'scripts/export_nvblox_pointcloud.py', 'scripts/surface_support.py', 't701_pick/live_mapping.py', 't701_pick/dynamic_sorting.py', 't701_pick/sorting_monitor.py', 't701_pick/sorting_disturbances.py', 't701_pick/stack_randomization.py', 't701_pick/stack_plan.py', 't701_pick/multi_grasp_selection.py', 't701_pick/multi_task_plan.py', 't701_pick/cumotion_bounds.py', 'ros2_ws/src/t701_moveit_config/config/cumotion_optimizer.yaml', 't701_pick/multi_evaluation.py', 'outputs/assets/cumotion/world_grippers_dense.json', 'outputs/assets/cumotion/world_wrists_5mm.json', 't701_pick/stack_evaluation.py', 't701_pick/cumotion_core.py', 'scripts/run_snack_foundation.py',
                'scripts/run_t701_graspgenx.py', 't701_pick/snack_plan.py',
                't701_pick/mesh_validation.py', 't701_pick/snack_segmentation.py',
                't701_pick/grounded.py', 'scripts/run_grounded_sam2.py', 'config/grounded_sam2.json',
                't701_pick/direct_cumotion.py', 't701_pick/sdk_client.py', 't701_pick/dual_plan.py', 'scripts/build_multi_runner.py', 'scripts/prepare_dense_gripper_spheres.py', 't701_pick/sdk_offline.py']
source_sha = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_paths}
report = {'status': 'running', 'seed': a.seed, 'yaw_degrees': a.yaw,
          'depth_source': a.depth_source, 'objects': {}, 'pipeline_source_sha256': source_sha,
          'task':'physical_multi_instance_sorting','top_object':a.top,'bottom_object':'chips' if a.top=='oreo' else 'oreo',
          'physical_attachment':False,'perception_uses_ground_truth':False,
          'initial_scene_configuration':scene_configuration}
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
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    from scipy.spatial.transform import Rotation
    from t701_pick.isaac_scene import sensor, wrist_sensor, box
    from t701_pick.snack_plan import select_grasp
    from t701_pick.stack_plan import StackMotion, stack_destination
    from t701_pick.stack_evaluation import evaluate_stack
    from t701_pick.direct_cumotion import DirectCuMotion
    from t701_pick.dual_plan import SIDES
    from isaacsim.core.simulation_manager import SimulationManager
    from t701_pick.multi_sorting import COLORS,CARTON,tray_layout,inside_tray
    from t701_pick.multi_grasp_selection import select_for_tray
    def prepare_scene(stage):
        global actors,spawn,trays,plates
        from t701_pick.multi_sorting import COLORS,CARTON,tray_layout,inside_tray
        for unused in ('top_object','bottom_object','yaw_degrees'):report.pop(unused,None)
        from isaacsim.core.experimental.prims import RigidPrim
        from isaacsim.core.utils.stage import add_reference_to_stage
        import shutil
        archive=a.output/'source_snapshot';archive.mkdir()
        for relative in source_paths:
            dest=archive/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,dest)
        actors={};spawn=[];trays=tray_layout()
        for category,sign in [('oreo',1),('chips',-1)]:
            for idx,(x,y,yaw) in enumerate([(.275,.10,-90),(.36,.225,18),(.35,.295,0)],1):
                spawn.append({'name':f'{category}_{idx:02d}','category':category,'position':[x,sign*y,.118],
                              'yaw':sign*yaw,'size_m':list(CARTON)})
        for sign,categories in [(1,['red','yellow','yellow']),(-1,['blue','green','green'])]:
            counts={}
            for (x,y),category in zip([(.49,.12),(.32,.05),(.285,.24)],categories):
                counts[category]=counts.get(category,0)+1
                spawn.append({'name':f'{category}_{counts[category]:02d}','category':category,
                              'position':[x,sign*y,.1195],'yaw':0.,'size_m':[.035]*3})
        for item in spawn:
            path=('/World/leftCarton' if item['name']=='oreo_01' else '/World/rightCarton' if item['name']=='chips_01' else '/World/Item_'+item['name'])
            if item['category'] in ('oreo','chips'):
                asset='cookie_carton.usda' if item['category']=='oreo' else 'chip_carton.usda'
                if item['name'] not in ('oreo_01','chips_01'):
                    scene.add_reference_to_stage(usd_path=str(ROOT/'assets/snack_boxes'/asset),path=path)
                api=UsdGeom.XformCommonAPI(stage.GetPrimAtPath(path));api.SetTranslate(Gf.Vec3d(*item['position']))
                api.SetRotate(Gf.Vec3f(0.,0.,item['yaw']))
            else:
                box(stage,path,item['position'],item['size_m'],COLORS[item['category']],dynamic=True)
                UsdGeom.XformCommonAPI(stage.GetPrimAtPath(path)).SetRotate(Gf.Vec3f(0.,0.,item['yaw']))
            actors[item['name']]=RigidPrim(path)
        plates=[]
        for category,tray in trays.items():
            x,y=tray['center'];sx,sy=tray['size']
            parts=[{'name':category+'_plate_base','position':[x,y,.102],'size':[sx,sy,.004]}]
            parts += [{'name':category+f'_rim_{n}','position':pos,'size':size} for n,(pos,size) in enumerate([
                ([x-sx/2,y,.108],[.003,sy,.012]),([x+sx/2,y,.108],[.003,sy,.012]),
                ([x,y-sy/2,.108],[sx,.003,.012]),([x,y+sy/2,.108],[sx,.003,.012])])]
            for part in parts:
                box(stage,'/World/'+part['name'],part['position'],part['size'],COLORS[category]);part['static']=True
                plates.append(part)
        unknown_obstacles=[{'name':f'unknown_post_{i}','position':[.295,sign*.365,.17],'size':[.024,.024,.14]}
                           for i,sign in enumerate((1,-1),1)]
        for item in unknown_obstacles:
            box(stage,'/World/'+item['name'],item['position'],item['size'],(.42,.43,.44))
        friction=UsdShade.Material.Get(stage,'/World/ContactMaterial')
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):UsdShade.MaterialBindingAPI.Apply(prim).Bind(friction,materialPurpose='physics')
        report.update(initial_scene_configuration={'objects':spawn,'trays':trays},expected_count=len(spawn),expected_pick_count=10,
            distractor_categories=['red','blue'],
            categories={c:sum(s['category']==c for s in spawn) for c in COLORS},
            camera_model={'head':'ideal nominal D435i-like rectified stereo, 50mm baseline',
                          'wrists':'two ideal D405-like RGB-D cameras','hardware_calibrated':False},
            limitations=['Grounding DINO text prompts and SAM 2.1 masks with registered object dimensions',
                         'offline model inference: simulation pauses during inference',
                         'FoundationPose untextured meshes have geometric symmetries'])
        report['evaluation_only_unknown_obstacle_configuration']=unknown_obstacles
    scene.scene_initializer=prepare_scene
    (stage, objects, destinations, _, _, k, optical, robot, indices, fingers,
     initial_q, command, set_command, timeline, _) = scene.setup_scene()
    clutter_paths = [prim.GetPath() for prim in stage.Traverse()
                     if prim.GetName().endswith('_clutter_cube') or prim.GetName() in ('leftPlace','rightPlace')]
    for path in clutter_paths:
        stage.RemovePrim(path)
    resolution = (720, 960)
    eye, target = np.array([.07, 0., .90]), np.array([.32, 0., .10])
    head, k, optical = sensor('/World/D435i/Left', eye, target, resolution, tick_rate=30.)
    shift = optical[:3, 0]*.05
    head_right, _, _ = sensor('/World/D435i/Right', eye+shift, target+shift, resolution, tick_rate=30.)
    overview, _, _ = sensor('/World/SortOverview', [1.25, -.85, 1.05], [.18, 0., .30], (600, 800))
    bodies = {prim.GetName(): prim for prim in stage.Traverse()}
    wrists = {s: wrist_sensor(stage, bodies[s[0]+'_joint7_link'], (480, 640), 30., depth=True) for s in SIDES}
    cameras = {'overview': overview, 'head': head, 'left_d405': wrists['left'], 'right_d405': wrists['right']}
    for item in plates:
        item['static'] = True
    streams = {}
    import shutil
    executable = shutil.which('ffmpeg')
    if not executable:
        raise RuntimeError('FFmpeg required')
    video_path = a.output/'t701_multi_object_sorting.mp4'
    video_log = (a.output/'video.log').open('w')
    video = subprocess.Popen([executable, '-y', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
        '-pixel_format', 'rgb24', '-video_size', '1920x1080', '-framerate', '15', '-i', 'pipe:0',
        '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(video_path)], stdin=subprocess.PIPE, stderr=video_log,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    last_video = -1.
    phase = 'camera warmup'
    monitor=fixture=None;video_frames=0;map_obstacles=[];map_image=None;map3d_image=None;planned_tcp_path=None;blocked_tcp_path=None
    completed=[];active_name=None;sizes={};categories={};vision_poses = {}; selected = {}; candidates = None; target_object = None; selected_depth = None
    from PIL import ImageFont
    title_font=ImageFont.truetype('C:/Windows/Fonts/msjh.ttc',28)
    overlay_font=ImageFont.truetype('C:/Windows/Fonts/msjh.ttc',12)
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
        if camera_name=='head' and phase.startswith('perception_nvblox') and map_image is not None:
            return map3d_image if phase.endswith('3d') else map_image
        if camera_name=='head' and phase=='perception_grounded':return grounded_view
        rgb=frame(camera)[...,:3].copy()
        if camera_name=='head' and phase=='perception_stereo' and selected_depth is not None:
            z=selected_depth;t=np.clip(np.nan_to_num((z-.60)/.55),0,1)
            color=np.stack([np.clip(1.5-np.abs(4*t-c),0,1) for c in (3,2,1)],axis=-1)*255
            rgb=np.where((z>0)[...,None],rgb*.40+color*.60,rgb).astype(np.uint8)
        im=Image.fromarray(rgb)
        if camera_name not in ('overview','head'):return im
        intrinsic=k if camera_name=='head' else np.array([[600,0,400],[0,600,300],[0,0,1.]])
        cp=optical if camera_name=='head' else overview_pose;d=ImageDraw.Draw(im)
        def draw_pose(pose,color,label,size=None,display_label=True):
            half=np.asarray(size if size is not None else sizes.get(label,CARTON))/2
            pts=np.array([[x,y,z,1] for x in (-half[0],half[0]) for y in (-half[1],half[1]) for z in (-half[2],half[2])])
            uv=project_points((pose@pts.T).T[:,:3],intrinsic,cp)
            for i in range(8):
                for j in range(i+1,8):
                    if (i^j).bit_count()==1:d.line([tuple(uv[i]),tuple(uv[j])],fill=color,width=2)
            axes=np.array([[0,0,0,1],[.05,0,0,1],[0,.05,0,1],[0,0,.05,1]])
            q=project_points((pose@axes.T).T[:,:3],intrinsic,cp)
            for n,c in enumerate(((250,70,60),(100,230,30),(40,140,255)),1):d.line([tuple(q[0]),tuple(q[n])],fill=c,width=2)
            if display_label:d.text(tuple(np.mean(uv,axis=0)+[6,-16]),label,font=overlay_font,fill=color,stroke_width=1,stroke_fill='black')
        stationary=phase.startswith('perception') or phase in ('camera warmup','camera observations captured','pick_approach','pick_descend')
        for name,pose in vision_poses.items():
            if name!=active_name or stationary:draw_pose(pose,(118,220,20),name,display_label=(phase=='perception_pose' or name==active_name))
        if candidates and active_name and phase in ('perception_grasp_candidates','perception_grasp_selected'):
            obj=candidates['objects'][active_name]
            for idx in np.argsort(obj['scores'])[::-1][:12]:
                tcp=np.array(obj['world_from_tcp'][idx]);local=np.array([[-.04,-.0375,0,1],[.018,-.0375,0,1],[-.04,.0375,0,1],[.018,.0375,0,1]])
                u=project_points((tcp@local.T).T[:,:3],intrinsic,cp)
                for i,j in ((0,1),(2,3),(0,2)):d.line([tuple(u[i]),tuple(u[j])],fill=(90,155,190),width=1)
        if active_name in selected and stationary:
            tcp=selected[active_name];u=project_points(np.array([tcp[:3,3],tcp[:3,3]-.06*tcp[:3,0]]),intrinsic,cp)
            d.line([tuple(u[0]),tuple(u[1])],fill=(255,190,20),width=4)
        if target_object is not None:draw_pose(target_object,(40,190,255),'TARGET '+str(categories.get(active_name,'')),sizes.get(active_name,CARTON))
        for obstacle in map_obstacles+(monitor.alerts if monitor else []):
            transform=np.eye(4);transform[:3,3]=obstacle['position']
            draw_pose(transform,(255,150,30),'NVBLOX '+obstacle['name'][-1],obstacle['size'])
        if phase in ('perception_grasp_selected','sort_transfer') and planned_tcp_path is not None:
            u=project_points(planned_tcp_path,intrinsic,cp)
            d.line([tuple(p) for p in u],fill=(30,220,255),width=3)
            if monitor and monitor.before_position is not None:
                draw_pose(monitor.before_position,(255,110,65),'OLD',sizes[active_name])
            if blocked_tcp_path is not None:
                u=project_points(blocked_tcp_path,intrinsic,cp)
                for i in range(0,len(u)-1,3):d.line([tuple(u[i]),tuple(u[min(i+1,len(u)-1)])],fill=(255,80,60),width=2)
        for category,tray in trays.items():
            p=project_points(np.array([[*tray['center'],.11]]),intrinsic,cp)[0]
            d.text(tuple(p),category.upper(),fill=tuple(int(c*255) for c in COLORS[category]),font=overlay_font,stroke_width=1,stroke_fill='black')
        return im
    def record(force=False):
        global last_video,video_frames
        now=SimulationManager.get_simulation_time()
        if not force and now-last_video<1/15-.0001:return
        canvas=Image.new('RGB',(1920,1080),(17,22,28));d=ImageDraw.Draw(canvas)
        d.text((24,12),'T701  Mixed-object sorting  |  10 targets / 4 trays / 2 distractors',font=title_font,fill='white')
        technology={'perception_grounded':'Grounding DINO + SAM 2.1','perception_stereo':'FoundationStereo depth','perception_pose':'FoundationPose 6DoF','perception_nvblox_2d':'nvblox ESDF slice','perception_nvblox_3d':'nvblox 3D ESDF','perception_grasp_candidates':'GraspGen-X candidates','perception_grasp_selected':'GraspGen-X selected TCP'}
        phase_label=technology.get(phase,('cuMotion + ESDF / '+phase) if phase.startswith(('pick_','sort_')) or phase=='park' else phase)
        d.text((24,53),f'{now:.2f}s  {phase_label}  {active_name or chr(32)}   Sorted: {len(completed)}/10',font=label_font,fill=(118,220,30))
        main='head' if phase in ('perception_stereo','perception_grounded','perception_pose') else 'overview'
        names=[main]+(['overview','left_d405','right_d405'] if main=='head' else ['head','left_d405','right_d405'])
        for i,name in enumerate(names):
            x,y,w,h=(24,100,1264,948) if i==0 else (1310,100+(i-1)*325,421,316)
            canvas.paste(annotated(name,cameras[name]).resize((w,h)),(x,y))
            d.rectangle((x,y,x+w,y+32),fill=(17,22,28));d.text((x+8,y+2),('NVBLOX ESDF' if name=='head' and phase.startswith('perception_nvblox') else name.upper()),font=label_font,fill='white')
        if phase=='perception_stereo':
            stats=report.get('stereo',{});d.rectangle((32,995,1240,1040),fill=(17,22,28))
            d.text((40,1001),f"FoundationStereo | valid {stats.get('valid_depth_fraction',0):.1%} | median RGB-D difference {1000*stats.get('rgbd_comparison_median_abs_error_m',0):.2f} mm",font=label_font,fill='white')
        legend='CYAN: planned TCP | RED DASHED: blocked straight reference (not executed)' if blocked_tcp_path is not None else 'RED / BLUE blocks: keep on table  |  10 targets into 4 matching trays'
        if phase.startswith('perception_nvblox'):
            stats=report['nvblox'];legend=f"nvblox CUDA | voxel {1000*stats['voxel_size_m']:.0f} mm | {stats['unique_optical_views']} views | {stats['observed_voxels']:,} observed voxels | {len(stats['mapped_obstacles'])} obstacles"
        elif phase=='perception_grounded':legend='Grounding DINO | RGB boxes + scores     /     SAM 2.1 | per-instance masks'
        elif phase=='perception_pose':legend='FoundationPose | estimated 6DoF boxes and XYZ axes | static camera observation'
        elif phase=='perception_grasp_candidates':legend='GraspGen-X | diffusion + OBB candidates | screened by SDK IK and original CAD geometry'
        elif phase=='perception_grasp_selected':
            choice=report['objects'][active_name]['grasp_selection'];legend=f"GraspGen-X | selected {choice['source']} candidate | score {choice['confidence']:.3f} | complete pick/place path checked"
        d.text((24,1052),legend,font=label_font,fill=(200,210,215))
        if monitor:
            d.rectangle((920,8,1900,84),fill=(17,22,28))
            d.text((942,14),f'LIVE NVBLOX   |   {len(monitor.mapper.history)} updates   |   {len(map_obstacles)+len(monitor.alerts)} obstacles',
                   font=title_font,fill=(118,220,30))
            label=monitor.notice if now<monitor.until else 'Head RGB-D during motion   /   3-view rescan at park'
            if monitor.review and phase in ('perception_grasp_selected','sort_transfer'):
                label=monitor.review
                d.rectangle((0,1048,1920,1080),fill=(17,22,28))
                d.text((24,1052),'RED DASHED: rejected prior TCP path (never executed)    |    CYAN: new cuMotion path',font=label_font,fill=(255,215,120))
            d.text((942,53),label,font=label_font,fill=(230,235,240))
        if a.dynamic:
            with (a.output/'video_frames.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(frame=video_frames,time_s=now,phase=phase,object=active_name))+'\n')
        video.stdin.write(np.asarray(canvas).tobytes());last_video=now;video_frames+=1
    def step(count=1, recording=True):
        for _ in range(count):
            robot.set_dof_position_targets(command)
            app.update()
            if recording:
                record()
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
    def execute(segment):
        global phase,last_guard,runtime_checks
        # Identify the executed path even when grasp selection discarded other
        # successful plans for the same object and phase.
        path = np.column_stack([segment.paths[side] for side in SIDES]).astype('<f8')
        report.setdefault('executed_segments', []).append({
            'object': active_name, 'phase': segment.phase, 'seconds': segment.seconds,
            'start_s': SimulationManager.get_simulation_time(), 'command_index': len(trace),
            'path_sha256': hashlib.sha256(path.tobytes()).hexdigest()})
        phase=segment.phase;report['current_stage']=phase;save()
        print('T701_STACK '+json.dumps({'phase':phase,'status':'executing'}),flush=True)
        began=SimulationManager.get_simulation_time()
        while True:
            alpha=min(1.,(SimulationManager.get_simulation_time()-began)/segment.seconds)
            if fixture:
                fixture.step(stage,actors,active_name,phase,SimulationManager.get_simulation_time())
            set_command(segment.state(alpha));step();now=SimulationManager.get_simulation_time()
            if monitor:
                fixture.observe_truth(actors,now)
                if now-monitor.previous>=1.-1e-5:
                    monitor.moving_update(now,active_name,segment,joint_state(),frame(head,'distance_to_image_plane').squeeze())
            if now-last_guard>=.10:
                from t701_pick.dual_plan import state_of
                measured=robot.get_dof_positions().numpy().reshape(-1)
                live_q={s:measured[indices[s]].tolist() for s in SIDES}
                live_gaps={s:float(measured[fingers[s][0]]-measured[fingers[s][1]]) for s in SIDES}
                states=[state_of(live_q,live_gaps),segment.state(min(1.,alpha+.10/segment.seconds))]
                check=scene.arms['right'].request('mesh_collision',states=states,table=scene.table,objects=segment.objects)
                runtime_checks+=1
                sample={'time_s':now,'state':state_of(live_q,live_gaps),'object':active_name}
                if active_name in actors:
                    pp,qq=actors[active_name].get_world_poses()
                    sample['object_pose']={'position':pp.numpy()[0].tolist(),'quaternion_wxyz':qq.numpy()[0].tolist()}
                evaluation_trace.append(sample)
                if not check['safe']:raise RuntimeError('Runtime mesh guard stopped '+phase+': '+str(check))
                last_guard=now
            trace.append([now,*command.tolist()])
            if alpha>=1:break
        step(30)
        folder=a.output/'phase_observations'/active_name/phase;folder.mkdir(parents=True)
        for name,camera in cameras.items():Image.fromarray(frame(camera)[...,:3]).save(folder/(name+'.png'))
        for s in SIDES:np.save(folder/(s+'_d405_depth_m.npy'),frame(wrists[s],'distance_to_image_plane').squeeze())
    step(120,recording=False)
    phase='camera observations captured';step(45)
    capture=a.output/'capture';capture.mkdir()
    rgb=frame(head)[...,:3];depth=frame(head,'distance_to_image_plane').squeeze()
    np.savez_compressed(capture/'observation.npz',rgb=rgb,right_rgb=frame(head_right)[...,:3],depth_m=depth,K=k,world_from_optical=optical,baseline_m=.05)
    for name,camera in cameras.items():Image.fromarray(frame(camera)[...,:3]).save(capture/(name+'.png'))
    for side in SIDES:np.save(capture/(side+'_d405_depth_m.npy'),frame(wrists[side],'distance_to_image_plane').squeeze())
    measured=robot.get_dof_positions().numpy().reshape(-1)
    measured_state={s:measured[indices[s]].tolist() for s in SIDES}
    measured_state['openings']={s:float(measured[fingers[s][0]]-measured[fingers[s][1]]) for s in SIDES}
    (capture/'robot_joint_state.json').write_text(json.dumps(measured_state))
    (capture/'known_support_geometry.json').write_text(json.dumps(plates,indent=2))
    with (capture/'robot_geometry.log').open('w') as log:
        subprocess.run(['wsl','-d','Ubuntu-22.04','--',wsl_home+'/.venvs/t701-sdk-py310/bin/python',
            linux(ROOT/'scripts/export_robot_geometry.py'),'--state',linux(capture/'robot_joint_state.json'),
            '--output',linux(capture/'robot_geometry.json')],stdout=log,stderr=subprocess.STDOUT,check=True)
    (capture/'calibration.json').write_text(json.dumps({'K':k.tolist(),'world_from_optical':optical.tolist(),'baseline_m':.05,'depth_unit':'optical Z meters','hardware_calibrated':False},indent=2))
    initial_truth={n:{'position':actor.get_world_poses()[0].numpy()[0].tolist(),'quaternion_wxyz':actor.get_world_poses()[1].numpy()[0].tolist()} for n,actor in actors.items()}
    (a.output/'evaluation_initial_ground_truth.json').write_text(json.dumps(initial_truth,indent=2))
    if a.depth_source=='stereo':
        infer('run_snack_foundation.py',['stereo','--repo',linux(ROOT/'external/FoundationStereo'),'--capture',linux(capture),
              '--checkpoint',runtime+'/stereo-weights/23-51-11/model_best_bp2.pth','--output',linux(a.output/'stereo')],'stereo.log')
        selected_depth=np.load(a.output/'stereo/depth_m.npy')
    else:selected_depth=depth
    np.save(capture/'selected_depth.npy',selected_depth)
    valid=np.isfinite(selected_depth)&(selected_depth>0)&(depth>0)&(depth<2)
    report['stereo']={'valid_depth_fraction':float(np.mean(selected_depth>0)),
        'rgbd_comparison_median_abs_error_m':float(np.median(np.abs(selected_depth[valid]-depth[valid])))}
    phase='perception_stereo';step(120)
    from t701_pick.grounded import GroundedCamera
    report['current_stage']='grounding_dino_sam2';save()
    camera_inference=GroundedCamera(a.output,wsl_home,linux)
    segmentation=camera_inference.observe(capture,rgb,depth,k,optical)
    report['perception']=dict(detector='Grounding DINO Base',segmentation='SAM 2.1 Hiera Large',
                              input='head RGB',depth_use='association centers after segmentation',
                              initial='capture/grounded/predictions.json',reobservations={})
    grounded_view=Image.open(capture/'grounded/overlay.png').convert('RGB')
    phase='perception_grounded';step(150)
    detected_counts={c:sum(v['category']==c for v in segmentation.values()) for c in COLORS}
    report['detected_counts']=detected_counts;save()
    for name,found in segmentation.items():Image.fromarray(found['mask'].astype(np.uint8)*255).save(capture/(name+'_mask.png'))
    if detected_counts!=report['categories']:raise ValueError('Instance segmentation mismatch: '+str(detected_counts))
    manifest=[{'name':n,'category':v['category'],'size_m':v['size_m'],'mask':linux(capture/(n+'_mask.png'))} for n,v in segmentation.items()]
    (capture/'instances.json').write_text(json.dumps(manifest,indent=2))
    if a.capture_only:
        report.update(status='capture_only',note='No manipulation executed');save();step(60)
    else:
        infer('run_snack_foundation.py',['pose','--repo',linux(ROOT/'external/FoundationPose'),'--capture',linux(capture),
              '--depth',linux(capture/'selected_depth.npy'),'--instances',linux(capture/'instances.json'),'--output',linux(a.output/'pose')],'pose.log')
        poses=json.loads((a.output/'pose/report.json').read_text())
        object_poses={n:optical@np.asarray(v['optical_from_object']) for n,v in poses['objects'].items()}
        sizes={n:v['size_m'] for n,v in poses['objects'].items()};categories={n:v['category'] for n,v in poses['objects'].items()}
        vision_poses=object_poses.copy();phase='perception_pose';step(120)
        report['current_stage']='nvblox_gpu_mapping';save()
        with (a.output/'nvblox.log').open('w') as log:
            subprocess.run(['wsl','-d','Ubuntu-22.04','--','env','GLOG_minloglevel=2','LD_LIBRARY_PATH=/usr/lib/wsl/lib',
                wsl_home+'/t701-nvblox/.venv/bin/python',linux(ROOT/'scripts/run_nvblox_mapping.py'),
                '--capture',linux(capture),'--poses',linux(a.output/'pose/report.json'),'--output',linux(a.output/'nvblox')],
                stdout=log,stderr=subprocess.STDOUT,check=True)
        report['nvblox']=json.loads((a.output/'nvblox/report.json').read_text())
        map_obstacles=json.loads((a.output/'nvblox/mesh_guard_obstacles.json').read_text())
        artifact_env=os.environ.copy();artifact_env.pop('PYTHONNOUSERSITE',None)
        with (a.output/'pointcloud-export.log').open('w') as log:
            subprocess.run([os.environ.get('T701_HOST_PYTHON', 'C:/Python312/python.exe'),str(ROOT/'scripts/export_nvblox_pointcloud.py'),
                '--map',str(a.output/'nvblox'),'--capture',str(capture),'--output',str(a.output/'nvblox/pointcloud')],
                stdout=log,stderr=subprocess.STDOUT,check=True,env=artifact_env)
        map_image=Image.open(a.output/'nvblox/esdf_slice.png').convert('RGB')
        map3d_image=Image.open(a.output/'nvblox/pointcloud/nvblox_3d_map.png').convert('RGB')
        phase='perception_nvblox_2d';save();step(120)
        phase='perception_nvblox_3d';step(120)
        infer('run_t701_graspgenx.py',['--capture',linux(capture),'--poses',linux(a.output/'pose/report.json'),
              '--checkpoint-root',runtime+'/graspgenx_checkpoints','--gripper',linux(ROOT/'config/t701_graspgenx.json'),'--output',linux(a.output/'graspgenx')],'graspgenx.log')
        candidates=json.loads((a.output/'graspgenx/grasps.json').read_text())
        owners={n:'left' if p[1,3]>0 else 'right' for n,p in object_poses.items()}
        planner=DirectCuMotion(a.output,table=scene.table,payload_size=(.09,.05,.035),single_payloads=True,world_grippers=True,world_wrists=True,esdf_path=a.output/'nvblox/esdf.npz',
                free_space_phases=('pick_approach','sort_transfer','sort_retreat','park'))
        motion=StackMotion(scene.arms,planner,initial_q,dict.fromkeys(SIDES,.075),object_poses,owners,scene.table,
                           sizes=sizes,obstacles=plates+map_obstacles,release_gap=.042,open_after_park=True,pregrasp_opening=.05,stationary_static=True)
        report['planner_metadata']=planner.metadata;save()
        trace=[];evaluation_trace=[];runtime_checks=0;last_guard=-1.;slot_counts=dict.fromkeys(COLORS,0)
        # Remove the outer carton column before accessing the inner cubes.
        def task_rank(name):
            carton=categories[name] in ('oreo','chips');number=int(name.rsplit('_',1)[1])
            return (0 if carton and number==1 else 1 if not carton and number==1 else number if carton else 4,name)
        order=sorted((n for n in object_poses if categories[n] in trays),key=task_rank)
        report['execution_order']=order;save()
        from t701_pick.multi_task_plan import stage_task,revalidate_task_object
        report['whole_task_plan']={}
        def planning_progress(name,plan):
            report['current_stage']='whole_task_preflight_'+name
            if plan is not None:
                report['whole_task_plan'][name]={'world_from_tcp':plan['grasp'].tolist(),
                    'desired_world_from_object':plan['target'].tolist(),'grasp_selection':plan['selection'],
                    'phases':[s.phase for s in plan['segments']],
                    'phase_schedule':[{'phase':s.phase,'seconds':s.seconds,'schedule':s.schedule,
                        'start_gaps':s.start_gaps,'end_gaps':s.end_gaps} for s in plan['segments']]}
            save()
            print('T701_SORT '+json.dumps({'stage':report['current_stage'],'planned':len(report['whole_task_plan'])}),flush=True)
        staged=stage_task(motion,order,candidates['objects'],trays,categories,planning_progress)
        restored=all(np.array_equal(object_poses[n],pose) for n,pose in vision_poses.items())
        report['whole_task_preflight_observations_restored']=restored
        if not restored:raise RuntimeError('Whole-task preflight must restore all observed source poses')
        report['whole_task_preflight_passed']=len(staged)==len(order);save()
        if a.dynamic:
            from t701_pick.sorting_monitor import Monitor
            from t701_pick.sorting_disturbances import Disturbances
            monitor=Monitor(a.output,linux,wsl_home,ROOT,k,optical,plates,motion,map_obstacles,
                            categories,candidates['objects'],infer,runtime,report)
            fixture=Disturbances()
            report['evaluation_only_disturbances']=fixture.events
        def joint_state():
            q=robot.get_dof_positions().numpy().reshape(-1)
            return {s:q[indices[s]].tolist() for s in SIDES} | {'openings':{s:float(q[fingers[s][0]]-q[fingers[s][1]]) for s in SIDES}}
        for active_name in order:
            category=categories[active_name];side=owners[active_name];tray=trays[category]
            phase='perception_grasp_candidates';step(45)
            report['current_stage']='full_pick_place_preflight_'+active_name;save()
            from t701_pick.multi_grasp_selection import select_for_tray
            plan=staged[active_name]
            if monitor:
                plan,plan_check=monitor.next_plan(active_name,plan,tray,slot_counts[category])
            else:
                motion.pending_segments,plan_check=revalidate_task_object(motion,active_name,plan)
            grasp=plan['grasp'];selection=plan['selection'];target_object=plan['target']
            selected[active_name]=grasp
            report['objects'][active_name]={'category':category,'arm':side,'target_plate':category,
                'world_from_object':object_poses[active_name].tolist(),'size_m':sizes[active_name],
                'world_from_tcp':grasp.tolist(),'grasp_selection':selection,'plan_revalidation':plan_check,
                'desired_world_from_object':target_object.tolist(),'status':'running'}
            transfer=next(s for s in motion.pending_segments if s.phase=='sort_transfer')
            indices_path=np.linspace(0,len(transfer.paths[side])-1,40,dtype=int)
            planned_tcp_path=np.asarray([scene.arms[side].fk(transfer.paths[side][i])[:3,3] for i in indices_path])
            straight=np.linspace(planned_tcp_path[0],planned_tcp_path[-1],80)
            field=planner.core.esdf
            straight_clearance=float(np.min(field.distances(straight)))
            planned_clearance=float(np.min(field.distances(planned_tcp_path)))
            blocked_tcp_path=straight if straight_clearance<0 else None
            report['objects'][active_name]['avoidance']={'straight_tcp_intersects_map':straight_clearance<0,
                'straight_tcp_min_esdf_m':straight_clearance,'planned_tcp_min_esdf_m':planned_clearance,
                'planned_tcp_path':planned_tcp_path.tolist(),'straight_tcp_is_unexecuted_geometric_reference':True}
            if monitor:
                blocked_tcp_path=monitor.rejected_path
                plan_check['video_frame']=video_frames
            phase='perception_grasp_selected';save();step(180 if monitor and monitor.review else 45)
            for segment in motion.pending_segments:
                motion.q={s:segment.paths[s][-1].copy() for s in SIDES};motion.gaps=dict(segment.end_gaps)
                execute(segment)
                kind=segment.phase.removeprefix('pick_').removeprefix('sort_')
                if kind=='lift':
                    lifted=bool(actors[active_name].get_world_poses()[0].numpy()[0,2]>.176)
                    report['objects'][active_name]['physical_lifted']=lifted;save()
                    if not lifted:raise RuntimeError('Friction grasp did not lift '+active_name)
                if kind=='release':step(60)
            object_poses[active_name]=target_object.copy();vision_poses.pop(active_name,None)
            # Reobserve the released object with FoundationPose before adding it
            # as a stationary collision obstacle for the next pickup.
            folder=a.output/'reobservations'/active_name;folder.mkdir(parents=True)
            fresh_rgb=frame(head)[...,:3];fresh_depth=frame(head,'distance_to_image_plane').squeeze()
            np.savez_compressed(folder/'observation.npz',rgb=fresh_rgb,depth_m=fresh_depth,K=k,world_from_optical=optical)
            found=camera_inference.observe(folder,fresh_rgb,fresh_depth,k,optical)
            report['perception']['reobservations'][active_name]=(folder/'grounded/predictions.json').relative_to(a.output).as_posix()
            matching=[v for v in found.values() if v['category']==category]
            if not matching:raise RuntimeError('Released instance was not visible in RGB-D')
            candidate=min(matching,key=lambda v:np.linalg.norm(v['center_measured'][:2]-target_object[:2,3]))
            if np.linalg.norm(candidate['center_measured'][:2]-target_object[:2,3])>.035:raise RuntimeError('Released instance association failed')
            Image.fromarray(candidate['mask'].astype(np.uint8)*255).save(folder/'mask.png')
            (folder/'instances.json').write_text(json.dumps([{'name':active_name,'category':category,'size_m':sizes[active_name],'mask':linux(folder/'mask.png')}]))
            infer('run_snack_foundation.py',['pose','--repo',linux(ROOT/'external/FoundationPose'),'--capture',linux(folder),
                  '--instances',linux(folder/'instances.json'),'--output',linux(folder/'pose')],active_name+'-reobserve.log')
            fresh_pose=json.loads((folder/'pose/report.json').read_text())['objects'][active_name]
            object_poses[active_name]=optical@np.asarray(fresh_pose['optical_from_object'])
            vision_poses[active_name]=object_poses[active_name].copy()
            report['objects'][active_name]['released_observed_pose']=object_poses[active_name].tolist()
            completed.append(active_name);slot_counts[category]+=1;planned_tcp_path=None;blocked_tcp_path=None
            if monitor:
                report['current_stage']='parked_rescan';save()
                wrist_depths={s:frame(wrists[s],'distance_to_image_plane').squeeze() for s in SIDES}
                updated=monitor.parked(SimulationManager.get_simulation_time(),active_name,order[len(completed):],
                                       fresh_rgb,fresh_depth,wrist_depths,joint_state(),found)
                for n in updated:vision_poses[n]=object_poses[n].copy()
                map_obstacles=monitor.posts
                monitor.events['scans'][-1]['video_frame']=video_frames
                monitor.review=None
                target_object=None
                phase='nvblox + RGB-D  |  refreshed map & remaining items'
                step(45)
            report['objects'][active_name]['status']='placed';report['completed']=completed.copy();save()
        active_name=None;target_object=None;phase='all categories sorted / stability check';step(180)
        def actor_pose(actor):
            pos,quat=actor.get_world_poses();q=quat.numpy()[0];pose=np.eye(4)
            pose[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();pose[:3,3]=pos.numpy()[0];return pose
        evaluations=[]
        for name,row in report['objects'].items():
            measured=actor_pose(actors[name]);size=row['size_m'];tray=trays[row['category']]
            inside=inside_tray(measured,size,tray);target=np.asarray(row['desired_world_from_object'])
            stable_height=bool(abs(measured[2,3]-(.104+size[2]/2))<.008)
            row['evaluation']={'inside_matching_tray':inside,'height_valid':stable_height,
                'xy_error_mm':float(np.linalg.norm(measured[:2,3]-target[:2,3])*1000),'final_pose':measured.tolist(),
                'passed':bool(inside and stable_height and row.get('physical_lifted'))}
            evaluations.append(row['evaluation']['passed'])
        distractors={}
        for name in ('red_01','blue_01'):
            pose=actor_pose(actors[name]);before=np.asarray(initial_truth[name]['position'])
            distance=float(np.linalg.norm(pose[:3,3]-before))
            distractors[name]={'displacement_mm':distance*1000,'left_on_table':bool(distance<.003 and abs(pose[2,3]-.1175)<.005)}
        report['distractor_evaluation']=distractors
        from t701_pick.multi_evaluation import evaluate_unknown_obstacles
        initial_posts=report['evaluation_only_unknown_obstacle_configuration']
        if monitor:
            from t701_pick.sorting_disturbances import evaluate
            report['unknown_obstacle_evaluation']=evaluate(evaluation_trace,initial_posts,fixture,sizes,scene.arms['right'])
            revisions={n:v['plan_revalidation'] for n,v in report['objects'].items() if v['plan_revalidation']['replanned']}
            report['recovery_passed']=bool(monitor.events['moved'] and all(n in revisions for n in monitor.events['moved'])
                and any('nvblox_obstacle_' in r['reason'] for r in revisions.values())
                and any(row['added'] for row in monitor.events['scans']) and len(completed)==10)
        else:
            report['unknown_obstacle_evaluation']=evaluate_unknown_obstacles(evaluation_trace,initial_posts,sizes,scene.arms['right'])
        report.update(status='passed' if report.get('recovery_passed',True) and len(evaluations)==10 and all(evaluations) and all(d['left_on_table'] for d in distractors.values()) and report['unknown_obstacle_evaluation']['passed'] else 'failed',
                      placed_count=sum(evaluations),runtime_mesh_checks=runtime_checks)
        phase=report['status'].upper();save();step(120)
        Image.fromarray(frame(overview)[...,:3]).save(a.output/'final_overview.png')
        stage.Export(str(a.output/'scene.usda'))
except BaseException as error:
    report.update(status='failed', error=str(error), traceback=traceback.format_exc())
    print(traceback.format_exc(), flush=True)
finally:
    if 'camera_inference' in globals():camera_inference.close()
    if 'runtime_checks' in globals():report['runtime_mesh_checks']=runtime_checks
    if 'trace' in globals():np.savez_compressed(a.output/'joint_targets.npz',trace=trace,dof_names=robot.dof_names)
    if 'evaluation_trace' in globals():(a.output/'evaluation_actual_trace.json').write_text(json.dumps(evaluation_trace))
    if 'motion' in globals():
        report['placement_ik_recoveries']=motion.ik_recoveries
    if 'monitor' in globals() and monitor:
        monitor.close()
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
