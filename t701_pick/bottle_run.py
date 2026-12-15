"""T701 bottle run. Only the evaluator accesses the PhysX bottle."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from t701_pick import bottle_grasp as perception
from t701_pick.dual_plan import SIDES, state_of
from t701_pick.stack_plan import StackMotion

ROOT = Path(__file__).resolve().parents[1]


def infer(out,save,table_z,report):
    wsl = ['wsl','-d','Ubuntu-22.04','--']
    home = subprocess.check_output(wsl+['printenv','HOME'],text=True).strip()
    def path(p):
        return subprocess.check_output(wsl+['wslpath','-u',p.as_posix()],text=True).strip()
    def launch(args,stage):
        save(stage)
        with (out/(stage+'.log')).open('w') as log:
            subprocess.run(wsl+args,stdout=log,stderr=subprocess.STDOUT,check=True)
    cap = out/'capture'
    folder = path(out)
    project = path(ROOT)
    config='bottle_oreo_grounded.json' if report.get('mixed') else 'bottle_grounded.json'
    launch([home+'/t701-grounded/.venv/bin/python',project+'/scripts/run_grounded_sam2.py',
            '--config',project+'/config/'+config,'--image',folder+'/capture/head.png',
            '--output',folder+'/capture/grounded'],'grounded_sam2')
    save('project_depth')
    report['vision'] = perception.cloud_from_mask(cap,table_z)
    measured = perception.measure(np.load(cap/'cloud.npy'),table_z)
    report['measured'] = measured
    runtime = home+'/t701-vision'
    launch(['env','XFORMERS_DISABLED=1','CUDA_HOME=/usr/local/cuda-12.8',
            'TORCH_CUDA_ARCH_LIST=12.0','LD_LIBRARY_PATH=/usr/lib/wsl/lib',
            'PYTHONPATH='+runtime+'/addons','MAX_JOBS=8',runtime+'/.venv/bin/python',
            project+'/scripts/infer_bottle_grasps.py','--cloud',folder+'/capture/cloud.npy',
            '--gripper',project+'/config/t701_graspgenx.json',
            '--checkpoint-root',runtime+'/graspgenx_checkpoints',
            '--output',folder+'/grasps.json'],'graspgenx')
    g = json.loads((out/'grasps.json').read_text())
    rows = perception.filter_candidates(g,measured)
    (out/'candidate_checks.json').write_text(json.dumps(rows,indent=2))
    report['graspgenx'] = dict(count=len(rows),sources=dict(Counter(g['candidate_source'])),
                              inference_s=g['inference_s'],accepted=sum(r['rejected'] is None for r in rows))
    if report.get('mixed'):
        predictions=json.loads((cap/'grounded/predictions.json').read_text())
        boxes=[o for o in predictions['instances'] if o['category']=='oreo']
        if len(boxes)!=1:
            raise RuntimeError('Expected one unambiguous Oreo detection')
        det=boxes[0]
        mask=cap/'grounded'/det['mask']
        Image.open(mask).save(cap/'oreo_mask.png')
        np.save(cap/'selected_depth.npy',np.load(cap/'observation.npz')['depth_m'])
        instances=[dict(name='oreo',category='oreo',mask=path(mask),size_m=det['size_m'])]
        (cap/'instances.json').write_text(json.dumps(instances))
        base=['env','XFORMERS_DISABLED=1','CUDA_HOME=/usr/local/cuda-12.8',
              'TORCH_CUDA_ARCH_LIST=12.0','LD_LIBRARY_PATH=/usr/lib/wsl/lib',
              'PYTHONPATH='+runtime+'/addons:'+project+'/external/FoundationPose/mycpp',
              'MAX_JOBS=8',runtime+'/.venv/bin/python']
        launch(base+[project+'/scripts/run_snack_foundation.py','pose','--repo',
                     project+'/external/FoundationPose','--capture',folder+'/capture',
                     '--instances',folder+'/capture/instances.json','--output',folder+'/pose'],'foundationpose_oreo')
        fp=json.loads((out/'pose/report.json').read_text())
        box=fp['objects']['oreo']
        world=np.load(cap/'observation.npz')['world_from_optical']@np.asarray(box['optical_from_object'])
        report['oreo']=dict(detection=det,pose=world.tolist(),size_m=box['size_m'],pose_s=fp.get('elapsed_s'))
        launch(base+[project+'/scripts/run_t701_graspgenx.py','--capture',folder+'/capture',
                     '--poses',folder+'/pose/report.json','--output',folder+'/oreo',
                     '--gripper',project+'/config/t701_graspgenx.json',
                     '--checkpoint-root',runtime+'/graspgenx_checkpoints'],'graspgenx_oreo')
    return measured,g,rows


def preflight(ctx):
    out,save,report = ctx['out'],ctx['save'],ctx['report']
    scene,ready,basket = ctx['scene'],ctx['initial_q'],ctx['basket']
    table = scene.table
    measured,g,rows = infer(out,save,table['position'][2]+table['size'][2]/2,report)
    save('select')
    mixed=report.get('mixed')
    clearance = .096 if mixed else .106
    attempts = report['ik_failures'] = []
    choice,pick_line,drop_line = perception.select(scene.arms['right'],ready['right'],g,measured,
                                         rows,basket,clearance,attempts,slot=[.330,-.365] if mixed else None)
    report['selected'] = choice
    pose = np.asarray(measured['world_from_extent'])
    obstacles=list(basket)
    if mixed:
        oreo=report['oreo']
        box=np.asarray(oreo['pose'])
        obstacles.append(dict(name='observed_oreo',position=box[:3,3].tolist(),rotation=box[:3,:3].tolist(),
                              size=(np.array(oreo['size_m'])+.003).tolist(),static=True))
        second=select_oreo(ctx,clearance)
    first=plan_one(ctx,'bottle',pose,measured['envelope_m'],choice,pick_line,drop_line,
                   clearance,obstacles,out,report)
    if not mixed:
        return first
    ctx['planner'].close()
    ctx['planner']=None
    # Reserve the near lane after the bottle is released. Includes roll allowance.
    occupied=dict(name='bottle_lane',position=[.33,-.365,.141],size=[.25,.093,.066],static=True)
    choice2,pick2,drop2=second
    rest=plan_one(ctx,'oreo',box,oreo['size_m'],choice2,pick2,drop2,clearance,
                  list(basket)+[occupied],out/'oreo',oreo)
    for seg in rest:
        seg.phase='oreo_'+seg.phase
    return first+rest


def select_oreo(ctx,clearance):
    from t701_pick.bottle_ik import vertical,margin
    from t701_pick.stack_plan import flat_object_pose,destination_tcp
    arm=ctx['scene'].arms['right']
    ready=ctx['initial_q']['right']
    report=ctx['report']['oreo']
    pose=np.array(report['pose'])
    size=report['size_m']
    data=json.loads((ctx['out']/'oreo/grasps.json').read_text())['objects']['oreo']
    contact=pose[:3,3]+[0.,0.,.010]
    meta=dict(world_from_extent=pose.tolist(),contact=contact.tolist(),envelope_m=size)
    rows=perception.filter_candidates(data,meta)
    report.update(count=len(rows),checks=rows,ik_errors=[])
    for row in rows:
        if row['rejected']:
            continue
        tcp=np.array(data['world_from_tcp'][row['index']])
        tcp[:3,3]=contact
        flip=1 if tcp[1,1]>=0 else -1
        tcp[:3,1:3]*=flip
        target=flat_object_pose(pose,[.250,-.485],.128)
        drop=destination_tcp(tcp,pose,target)
        try:
            pick=vertical(arm,tcp,clearance,False,ready)
            put=vertical(arm,drop,clearance,False,pick[-1])
            chosen=dict(**row,tcp=tcp.tolist(),drop_tcp=drop.tolist(),target=target.tolist(),
                        symmetry=flip,min_joint_margin_rad=float(margin(arm,np.vstack([pick,put])).min()))
            report['selected']=chosen
            return chosen,pick,put
        except (ValueError,RuntimeError) as err:
            report['ik_errors'].append(dict(index=row['index'],error=str(err)))
    raise RuntimeError('No compatible Oreo grasp and tray placement')


def plan_one(ctx,name,pose,size,choice,pick_line,drop_line,clearance,obstacles,out,report):
    from t701_pick.direct_cumotion import DirectCuMotion
    scene,ready=ctx['scene'],ctx['initial_q']
    table=scene.table
    def save(stage):
        ctx['save'](stage if name=='bottle' else 'oreo_'+stage)
    grasp = np.asarray(choice['tcp'])
    target = np.asarray(choice['target'])
    save('initialize_cuMotion')
    start = time.perf_counter()
    planner = ctx['planner'] = DirectCuMotion(out,table=table,payload_size=size,
            tcp_from_payload=np.linalg.inv(grasp)@pose, single_payloads=True,
            world_grippers=True,world_wrists=True,
            free_space_phases=('pick_approach','sort_transfer','sort_retreat','park'))
    motion = StackMotion(scene.arms,planner,ready,dict.fromkeys(SIDES,.075),
                         {name:pose.copy()},{name:'right'},table,
                         clearance=clearance,sizes={name:size},obstacles=obstacles,
                         stationary_static=True,release_gap=.055 if name=='oreo' else .075,
                         open_after_park=name=='oreo',pregrasp_opening=.058 if name=='oreo' else .075)
    segments = []
    try:
        for kind in ('approach','descend','close','lift','transfer','lower','release','retreat'):
            phase = ('pick_' if kind in ('approach','descend','close','lift') else 'sort_')+kind
            save('plan_'+phase)
            line={'descend':pick_line[::-1],'lift':pick_line,'lower':drop_line[::-1]}.get(kind)
            segments.append(motion.phase(phase,kind,name,grasp,target,pregrasp_q=pick_line[-1],
                                         predrop_q=drop_line[-1],vertical_q=line))
        motion.poses[name] = target.copy()
        save('plan_park')
        segments.append(motion.park('park','right',ready))
    finally:
        report['planning'] = dict(elapsed_s=time.perf_counter()-start,
                    native_calls=sum(len(p['plans']) for p in planner.plans),
                    mesh_samples=sum(p.get('mesh_samples',0) for p in planner.plans),
                    valid=len(segments)==9 and all(p['success'] for p in planner.plans))
        (out/'plans.json').write_text(json.dumps(dict(metadata=planner.metadata,plans=planner.plans)))
    return segments


def run(ctx):
    from t701_pick.bottle_evaluation import evaluate
    out,save,report = ctx['out'],ctx['save'],ctx['report']
    scene,robot = ctx['scene'],ctx['robot']
    segments = preflight(ctx)
    now = ctx['SimulationManager'].get_simulation_time
    frames = out/'frames'
    frames.mkdir()
    t0 = now()
    last_guard = last_frame = -1.
    trace = []
    report.update(runtime_checks=0,preflight_passed=True)
    def sample(phase,segment=None,alpha=None):
        nonlocal last_guard,last_frame
        t = now()-t0
        measured = robot.get_dof_positions().numpy().reshape(-1)
        q = {s:measured[ctx['indices'][s]].tolist() for s in SIDES}
        gaps = {s:float(measured[f[0]]-measured[f[1]]) for s,f in ctx['fingers'].items()}
        if t-last_frame>=1/15-1e-5:
            imgs = ctx['frames']()
            canvas = Image.new('RGB',(2240,1200))
            for key,pos in [('overview',(0,0)),('head',(1280,0)),('right',(1280,720)),('left',(0,720))]:
                if key=='left':
                    canvas.paste(Image.fromarray(imgs[key]).resize((320,240)),(1920,720))
                else:
                    canvas.paste(Image.fromarray(imgs[key]),pos)
            number = len(trace)
            canvas.save(frames/f'{number:05d}.jpg',quality=95,subsampling=0)
            # PhysX state is logged for evaluation, never fed back to planning.
            pp,qq = ctx['actor'].get_world_poses()
            trace.append(dict(t_s=t,phase=phase,p=pp.numpy()[0].tolist(),wxyz=qq.numpy()[0].tolist(),
                              gap_m=gaps['right'],q=q['right'],frame=number))
            if report.get('mixed'):
                pp,qq=ctx['oreo'].get_world_poses()
                trace[-1]['oreo']=dict(p=pp.numpy()[0].tolist(),wxyz=qq.numpy()[0].tolist())
            last_frame=t
        if segment is not None and t-last_guard>=.10-1e-5:
            states = [state_of(q,gaps),segment.state(min(1.,alpha+.1/segment.seconds))]
            check = scene.arms['right'].request('mesh_collision',states=states,
                        table=scene.table,objects=segment.objects)
            report['runtime_checks']+=1
            if not check['safe']:
                raise RuntimeError('Runtime guard stopped '+phase+': '+str(check))
            last_guard=t
    try:
        sample('start')
        for seg in segments:
            save(seg.phase)
            began = now()
            report['phases'].append(dict(phase=seg.phase,start_s=began-t0,duration_s=seg.seconds))
            while True:
                alpha = min(1.,(now()-began)/seg.seconds)
                ctx['set_command'](seg.state(alpha))
                ctx['tick']()
                sample(seg.phase,seg,alpha)
                if alpha>=1.:
                    break
            while now()-began<seg.seconds+.32:
                ctx['tick']()
                sample(seg.phase,seg,1.)
        began = now()
        while now()-began<1.4:
            ctx['tick']()
            sample('settle')
    finally:
        (out/'trace.json').write_text(json.dumps(trace))
        report['recorded_frames']=len(trace)
    slot=np.array(report['selected']['target'])[:2,3] if report.get('mixed') else None
    result = evaluate(trace,report['fixture_for_evaluation'],ctx['basket'],report['measured'],slot=slot)
    passed=result['passed']
    if report.get('mixed'):
        from t701_pick.bottle_evaluation import evaluate_oreo
        extra=evaluate_oreo(trace,report['oreo'],ctx['basket'])
        report['oreo']['evaluation']=extra
        passed=passed and extra['passed']
    report.update(evaluation=result,status='passed' if passed else 'failed')
