"""Generate the independent demo runner from shared, reviewed camera plumbing."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
source=(root/'scripts/run_snack_stacking.py').read_text(encoding='utf-8')
prefix=source[:source.index('    # Existing target assets')]
prefix=prefix.replace('physical two-carton stacking with measured support alignment', 'multi-object sorting with three cameras and optional live obstacle mapping')
prefix=prefix.replace("p.add_argument('--top',", "p.add_argument('--dynamic',action='store_true',help='Run live mapping and two simulation disturbances')\np.add_argument('--capture-only',action='store_true')\np.add_argument('--top',")
prefix=prefix.replace("default=ROOT/'outputs/snack-stacking/trial-01'", "default=ROOT/'outputs/multi-object-sorting/attempt-01'")
prefix=prefix.replace("'scripts/run_snack_stacking.py',", "'scripts/run_multi_object_sorting.py', 'scripts/run_dual_isaac.py', 't701_pick/multi_sorting.py',")
prefix=prefix.replace("'t701_pick/stack_plan.py',", "'t701_pick/stack_plan.py', 't701_pick/multi_grasp_selection.py',")
prefix=prefix.replace("'t701_pick/multi_grasp_selection.py',", "'t701_pick/multi_grasp_selection.py', 't701_pick/multi_evaluation.py',")
prefix=prefix.replace("'t701_pick/multi_evaluation.py',", "'t701_pick/multi_evaluation.py', 'outputs/assets/cumotion/world_grippers_dense.json',")
prefix=prefix.replace("'outputs/assets/cumotion/world_grippers_dense.json',", "'outputs/assets/cumotion/world_grippers_dense.json', 'outputs/assets/cumotion/world_wrists_5mm.json',")
prefix=prefix.replace("'t701_pick/sdk_client.py',", "'t701_pick/sdk_client.py', 't701_pick/dual_plan.py', 'scripts/build_multi_runner.py', 'scripts/prepare_dense_gripper_spheres.py',")
prefix=prefix.replace("'t701_pick/multi_grasp_selection.py',", "'t701_pick/multi_grasp_selection.py', 't701_pick/multi_task_plan.py', 't701_pick/cumotion_bounds.py', 'ros2_ws/src/t701_moveit_config/config/cumotion_optimizer.yaml',")
prefix=prefix.replace("'t701_pick/multi_sorting.py',", "'t701_pick/multi_sorting.py', 't701_pick/native_esdf.py', 'scripts/export_robot_geometry.py', 'scripts/run_nvblox_mapping.py', 'scripts/export_nvblox_pointcloud.py', 'scripts/surface_support.py', 't701_pick/live_mapping.py', 't701_pick/dynamic_sorting.py', 't701_pick/sorting_monitor.py', 't701_pick/sorting_disturbances.py',")
prefix=prefix.replace("'stacking_report.json'", "'sorting_report.json'")
prefix=prefix.replace("'task':'physical_carton_stacking'", "'task':'physical_multi_instance_sorting'")
prefix=prefix.replace('from pxr import Gf, UsdGeom','from pxr import Gf, UsdGeom, UsdPhysics, UsdShade')
setup='''    from t701_pick.multi_sorting import COLORS,CARTON,tray_layout,inside_tray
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
'''
cameras=source[source.index('    resolution = (720, 960)'):source.index('    step(90, recording=False)')]
cameras=cameras.replace('    plates = []\n','')
cameras=cameras.replace("a.output/'t701_snack_stacking.mp4'", "a.output/'t701_multi_object_sorting.mp4'")
cameras=cameras.replace("'T701  Physical carton stacking  /  '+a.top+' on '+report['bottom_object']", "'T701  Mixed-object sorting  |  10 targets / 4 trays / 2 distractors'")
cameras=cameras.replace("f'{now:.2f}s  {phase}'", "f'{now:.2f}s  {phase}  {active_name or chr(32)}   Sorted: {len(completed)}/10'")
cameras=cameras.replace("    vision_poses = {};", "    completed=[];active_name=None;sizes={};categories={};vision_poses = {};")
cameras=cameras.replace("    completed=[];", "    monitor=fixture=None;video_frames=0;map_obstacles=[];map_image=None;map3d_image=None;planned_tcp_path=None;blocked_tcp_path=None\n    completed=[];")
cameras=cameras.replace("if camera_name=='head' and phase=='perception_stereo'", "if camera_name=='head' and phase=='perception_stereo'")
cameras=cameras.replace("        rgb=frame(camera)[...,:3].copy()", "        if camera_name=='head' and phase.startswith('perception_nvblox') and map_image is not None:\n            return map3d_image if phase.endswith('3d') else map_image\n        rgb=frame(camera)[...,:3].copy()")
cameras=cameras.replace('def draw_pose(pose,color,label):','def draw_pose(pose,color,label,size=None):')
cameras=cameras.replace("pts=np.array([[x,y,z,1] for x in (-.045,.045) for y in (-.0187,.0187) for z in (-.016,.016)])", "half=np.asarray(sizes.get(label,CARTON))/2\n            pts=np.array([[x,y,z,1] for x in (-half[0],half[0]) for y in (-half[1],half[1]) for z in (-half[2],half[2])])")
cameras=cameras.replace('half=np.asarray(sizes.get(label,CARTON))/2','half=np.asarray(size if size is not None else sizes.get(label,CARTON))/2')
start=cameras.index('        moving=phase not in')
end=cameras.index('        return im',start)
cameras=cameras[:start]+'''        stationary=phase.startswith('perception') or phase in ('camera warmup','camera observations captured','pick_approach','pick_descend')
        for name,pose in vision_poses.items():
            if name!=active_name or stationary:draw_pose(pose,(118,220,20),name)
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
            d.text(tuple(p),category.upper(),fill=tuple(int(c*255) for c in COLORS[category]),font=label_font,stroke_width=1,stroke_fill='black')
''' +cameras[end:]
cameras=cameras.replace("main='head' if phase in ('perception_stereo','perception_pose') else 'overview'", "main='head' if phase=='perception_stereo' else 'overview'")
cameras=cameras.replace("        video.stdin.write", "        if phase=='perception_stereo':\n            stats=report.get('stereo',{});d.rectangle((32,995,1240,1040),fill=(17,22,28))\n            d.text((40,1001),f\"FoundationStereo | valid {stats.get('valid_depth_fraction',0):.1%} | median RGB-D difference {1000*stats.get('rgbd_comparison_median_abs_error_m',0):.2f} mm\",font=label_font,fill='white')\n        video.stdin.write")
cameras=cameras.replace("d.text((x+8,y+2),name.upper(),font=label_font,fill='white')", "d.text((x+8,y+2),('NVBLOX ESDF' if name=='head' and phase.startswith('perception_nvblox') else name.upper()),font=label_font,fill='white')")
cameras=cameras.replace("        video.stdin.write", "        legend='CYAN: planned TCP | RED DASHED: blocked straight reference (not executed)' if blocked_tcp_path is not None else 'RED / BLUE blocks: keep on table  |  10 targets into 4 matching trays'\n        d.text((24,1052),legend,font=label_font,fill=(200,210,215))\n        video.stdin.write")
inference=source[source.index("    project_wsl = subprocess.check_output"):source.index("    if a.depth_source == 'stereo':")]
execute=source[source.index('    def execute(segment):'):source.index("    for kind in ('approach','descend','close','lift','transfer','lower','release','retreat'):")]
execute=execute.replace("folder=a.output/'phase_observations'/phase", "folder=a.output/'phase_observations'/active_name/phase")
execute=execute.replace("        phase=segment.phase;", """        # Identify the executed path even when grasp selection discarded other
        # successful plans for the same object and phase.
        path = np.column_stack([segment.paths[side] for side in SIDES]).astype('<f8')
        report.setdefault('executed_segments', []).append({
            'object': active_name, 'phase': segment.phase, 'seconds': segment.seconds,
            'start_s': SimulationManager.get_simulation_time(), 'command_index': len(trace),
            'path_sha256': hashlib.sha256(path.tobytes()).hexdigest()})
        phase=segment.phase;""")
execute=execute.replace("                runtime_checks+=1", "                runtime_checks+=1\n                sample={'time_s':now,'state':state_of(live_q,live_gaps),'object':active_name}\n                if active_name in actors:\n                    pp,qq=actors[active_name].get_world_poses()\n                    sample['object_pose']={'position':pp.numpy()[0].tolist(),'quaternion_wxyz':qq.numpy()[0].tolist()}\n                evaluation_trace.append(sample)")
tail=source[source.index('except BaseException as error:'):]
tail=tail.replace("    if 'motion' in globals():", "    if 'runtime_checks' in globals():report['runtime_mesh_checks']=runtime_checks\n    if 'trace' in globals():np.savez_compressed(a.output/'joint_targets.npz',trace=trace,dof_names=robot.dof_names)\n    if 'motion' in globals():")
tail=tail.replace("    if 'motion' in globals():", "    if 'evaluation_trace' in globals():(a.output/'evaluation_actual_trace.json').write_text(json.dumps(evaluation_trace))\n    if 'motion' in globals():")
task='''    step(120,recording=False)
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
        planner=DirectCuMotion(a.output,table=scene.table,payload_size=(.09,.05,.035),single_payloads=True,world_grippers=True,esdf_path=a.output/'nvblox/esdf.npz',
                free_space_phases=('pick_approach','sort_transfer','sort_retreat','park'))
        motion=StackMotion(scene.arms,planner,initial_q,dict.fromkeys(SIDES,.075),object_poses,owners,scene.table,
                           sizes=sizes,obstacles=plates+map_obstacles,release_gap=.042,open_after_park=True,pregrasp_opening=.05,stationary_static=True)
        report['planner_metadata']=planner.metadata;save()
        trace=[];evaluation_trace=[];runtime_checks=0;last_guard=-1.;slot_counts=dict.fromkeys(COLORS,0)
'''
loop='''        # Remove the outer carton column before accessing the inner cubes.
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
'''
# execute() remains outside the task's else block and is defined before usage.
setup_call=prefix[prefix.index('    (stage, objects, destinations,'):]
prefix=prefix[:prefix.index('    (stage, objects, destinations,')]
prefix+='    from t701_pick.multi_sorting import COLORS,CARTON,tray_layout,inside_tray\n'
prefix+='    from t701_pick.multi_grasp_selection import select_for_tray\n'
prefix+='    def prepare_scene(stage):\n        global actors,spawn,trays,plates\n'+''.join('    '+line+'\n' for line in setup.rstrip().splitlines())
prefix+="    scene.scene_initializer=prepare_scene\n"+setup_call
common=prefix+cameras+inference
task_head,task_else=task.split('    else:\n        infer(',1)
# There is another else in the depth selection, but only the exact newline matches.
result=common+task_head+'    else:\n        infer('+task_else
# The reusable execution function must be declared before the task begins.
execute=execute.replace("            set_command(segment.state(alpha));step();now=SimulationManager.get_simulation_time()", """            if fixture:
                fixture.step(stage,actors,active_name,phase,SimulationManager.get_simulation_time())
            set_command(segment.state(alpha));step();now=SimulationManager.get_simulation_time()
            if monitor:
                fixture.observe_truth(actors,now)
                if now-monitor.previous>=1.-1e-5:
                    monitor.moving_update(now,active_name,segment,joint_state(),frame(head,'distance_to_image_plane').squeeze())""")
tail=tail.replace('finally:',"finally:\n    if 'camera_inference' in globals():camera_inference.close()")
tail=tail.replace('    if planner:',"""    if 'monitor' in globals() and monitor:
        monitor.close()
    if planner:""")
result=common+execute+task+loop+tail
result=result.replace("    from t701_pick.snack_segmentation import segment_snacks\n","")
result=result.replace("        rgb=frame(camera)[...,:3].copy()", "        if camera_name=='head' and phase=='perception_grounded':return grounded_view\n        rgb=frame(camera)[...,:3].copy()")
result=result.replace('world_grippers=True,','world_grippers=True,world_wrists=True,')
# Keep small scene labels separate from the 1080p view/header typography.
result=result.replace("    label_font=", "    overlay_font=ImageFont.truetype('C:/Windows/Fonts/msjh.ttc',12)\n    label_font=")
result=result.replace('def draw_pose(pose,color,label,size=None):','def draw_pose(pose,color,label,size=None,display_label=True):')
result=result.replace('            d.text(tuple(np.mean(uv,axis=0)+[10,-30]),label,font=label_font,',
                      '            if display_label:d.text(tuple(np.mean(uv,axis=0)+[6,-16]),label,font=overlay_font,')
result=result.replace('draw_pose(pose,(118,220,20),name)',
                      "draw_pose(pose,(118,220,20),name,display_label=(phase=='perception_pose' or name==active_name))")
result=result.replace("category.upper(),fill=tuple(int(c*255) for c in COLORS[category]),font=label_font,",
                      "category.upper(),fill=tuple(int(c*255) for c in COLORS[category]),font=overlay_font,")
result=result.replace("main='head' if phase=='perception_stereo' else 'overview'",
                      "main='head' if phase in ('perception_stereo','perception_grounded','perception_pose') else 'overview'")
result=result.replace("        d.text((24,53),f'{now:.2f}s  {phase}",
    "        technology={'perception_grounded':'Grounding DINO + SAM 2.1','perception_stereo':'FoundationStereo depth','perception_pose':'FoundationPose 6DoF','perception_nvblox_2d':'nvblox ESDF slice','perception_nvblox_3d':'nvblox 3D ESDF','perception_grasp_candidates':'GraspGen-X candidates','perception_grasp_selected':'GraspGen-X selected TCP'}\n"
    "        phase_label=technology.get(phase,('cuMotion + ESDF / '+phase) if phase.startswith(('pick_','sort_')) or phase=='park' else phase)\n"
    "        d.text((24,53),f'{now:.2f}s  {phase_label}")
result=result.replace("        d.text((24,1052),legend,",
    "        if phase.startswith('perception_nvblox'):\n"
    "            stats=report['nvblox'];legend=f\"nvblox CUDA | voxel {1000*stats['voxel_size_m']:.0f} mm | {stats['unique_optical_views']} views | {stats['observed_voxels']:,} observed voxels | {len(stats['mapped_obstacles'])} obstacles\"\n"
    "        elif phase=='perception_grounded':legend='Grounding DINO | RGB boxes + scores     /     SAM 2.1 | per-instance masks'\n"
    "        elif phase=='perception_pose':legend='FoundationPose | estimated 6DoF boxes and XYZ axes | static camera observation'\n"
    "        elif phase=='perception_grasp_candidates':legend='GraspGen-X | diffusion + OBB candidates | screened by SDK IK and original CAD geometry'\n"
    "        elif phase=='perception_grasp_selected':\n"
    "            choice=report['objects'][active_name]['grasp_selection'];legend=f\"GraspGen-X | selected {choice['source']} candidate | score {choice['confidence']:.3f} | complete pick/place path checked\"\n"
    "        d.text((24,1052),legend,")
result=result.replace('        global last_video','        global last_video,video_frames')
result=result.replace('        video.stdin.write(np.asarray(canvas).tobytes());last_video=now',"""        if monitor:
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
                stream.write(json.dumps(dict(frame=video_frames,time_s=now,phase=phase,object=active_name))+'\\n')
        video.stdin.write(np.asarray(canvas).tobytes());last_video=now;video_frames+=1""")
(root/'scripts/run_multi_object_sorting.py').write_text(result,encoding='utf-8')
