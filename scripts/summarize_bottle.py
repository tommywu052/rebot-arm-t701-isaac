"""Aggregate all full trials, including failures, after rendering each one."""
from pathlib import Path
import argparse
import csv
import json
import subprocess
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation


def aggregate(root):
    rows, reports, frames, videos = [],[],[],[]
    captures=[]
    for f in sorted(root.glob('*/report.json'),key=lambda f:(f.parent.name.startswith('mixed'),f.parent.name)):
        r = json.loads(f.read_text(encoding='utf8'))
        if r['capture_only']:
            captures.append(f.parent.name)
            continue
        folder = f.parent
        if r['status']=='running':
            raise RuntimeError('Still running: '+str(folder))
        calls = folder/'cumotion_native_calls.jsonl'
        events = [json.loads(s) for s in calls.read_text().splitlines()] if calls.exists() else []
        cookie=r.get('oreo',{})
        extra=cookie.get('evaluation',{})
        second=folder/'oreo/cumotion_native_calls.jsonl'
        second_calls=[json.loads(s) for s in second.read_text().splitlines()] if second.exists() else []
        ev = r.get('evaluation',{})
        if r['status']=='passed':
            assert events and all(e['success'] for e in events)
            assert r['planning']['valid'] and r['preflight_passed'] and r['runtime_checks']>0
            assert len(events)==r['planning']['native_calls'] and all(ev['checks'].values())
            if r.get('mixed'):
                assert all(extra['checks'].values()) and cookie['planning']['valid']
                assert second_calls and all(c['success'] for c in second_calls)
                assert len(second_calls)==cookie['planning']['native_calls']
        m = r.get('measured',{})
        g = r.get('graspgenx',{})
        selected = r.get('selected',{})
        v = r.get('vision',{})
        setup = r.get('fixture_for_evaluation',{})
        det = v.get('detection',{})
        if ev:
            track = json.loads((folder/'trace.json').read_text())
            tcp = np.load(folder/'measured_tcp.npy')
            positions = np.asarray([t['p'] for t in track])
            rotations = Rotation.from_quat(np.asarray([t['wxyz'] for t in track])[:,[1,2,3,0]])
            phases = np.asarray([t['phase'] for t in track])
            held = np.isin(phases,['pick_lift','sort_transfer','sort_lower'])
            relative = rotations.inv().apply(tcp-positions)[held]
            ev['max_tcp_shift_in_bottle_mm'] = np.linalg.norm(relative-relative[0],axis=1).max()*1000
            pre_release = positions[phases=='sort_lower'][-1]
            ev['post_release_xy_motion_mm'] = np.linalg.norm(pre_release[:2]-positions[-1,:2])*1000
            slot=np.array(selected['target'])[:2,3]
            ev['slot_xy_error_mm']=np.linalg.norm(positions[-1,:2]-slot)*1000
            ev['release_slot_error_mm']=np.linalg.norm(pre_release[:2]-slot)*1000
            if r.get('mixed'):
                active=np.array([s.startswith('oreo_') or s=='settle' for s in phases])
                later=positions[active]
                ev['bottle_motion_during_oreo_mm']=float(np.linalg.norm(later-later[0],axis=1).max()*1000)
                oreo_xyz=np.array([s['oreo']['p'] for s in track])
                extra['oreo_motion_during_bottle_mm']=float(np.linalg.norm(oreo_xyz[~active]-oreo_xyz[0],axis=1).max()*1000)
        row = {'試次':folder.name,'亂數種子':r['seed'],'判定':r['status'],'最後階段':r['stage'],
               '起始 X (mm)':setup.get('x_m',0)*1000,'起始 Y (mm)':setup.get('y_m',0)*1000,
               '起始角度 (deg)':setup.get('yaw_deg'),'估測角度 (deg)':m.get('axis_deg'),
               'DINO 分數':det.get('score'),'SAM 預測 IoU':det.get('sam_iou'),
               '有效點數':v.get('points'),'量測直徑 (mm)':m.get('diameter_m',0)*1000,
               '量測長度 (mm)':m.get('length_m',0)*1000,'中心估測誤差 (mm)':ev.get('initial_center_error_mm'),
               '角度誤差 (deg)':ev.get('initial_axis_error_deg'),'候選總數':g.get('count'),
               '通過幾何篩選':g.get('accepted'),'選中分支':selected.get('source'),'候選索引':selected.get('index'),
               '抓姿分數':selected.get('score'),'接觸點修正 (mm)':selected.get('correction_m',0)*1000,
               'DINO (s)':v.get('detection_s'),'SAM (s)':v.get('segmentation_s'),
               'GraspGen-X (s)':g.get('inference_s'),'含初始化的規劃與檢查 (s)':r.get('planning',{}).get('elapsed_s'),
               'cuMotion 請求':len(events),'原生求解次數含重試':sum(e['native_attempts'] for e in events),
               '規劃幾何檢查樣本':r.get('planning',{}).get('mesh_samples'),'執行中檢查次數':r.get('runtime_checks'),
               '提起階段最大抬升 (mm)':ev.get('lift_mm'),'搬運最低抬升 (mm)':ev.get('transfer_min_lift_mm'),
               '搬運夾爪開口中位數 (mm)':ev.get('grip_gap_mm'),
               '夾持期間相對位移上限取樣值 (mm)':ev.get('max_tcp_shift_in_bottle_mm'),
               '鬆爪後水平移動 (mm)':ev.get('post_release_xy_motion_mm'),
               '釋放前水平偏差 (mm)':ev.get('release_xy_error_mm'),'靜止後距籃中心 (mm)':ev.get('center_xy_error_mm'),
               '最終最小內壁餘隙 (mm)':ev.get('min_wall_clearance_mm'),'落底高度誤差 (mm)':ev.get('rest_height_error_mm'),
               '末秒最大位移 (mm)':ev.get('last_second_motion_mm'),'模擬動作 (s)':ev.get('sim_s'),
               '整輪實際運算 (s)':r.get('elapsed_s')}
        row.update({'場景':'Oreo 與水瓶同盤' if r.get('mixed') else '水瓶入籃',
                    '擺放方式':'隨機' if setup.get('random_yaw',True) else '邊界角度',
                    '手肘姿勢':selected.get('elbow'),'升降最小關節餘量 (rad)':selected.get('min_joint_margin_rad'),
                    '水瓶距指定落點 (mm)':ev.get('slot_xy_error_mm'),
                    '水瓶鬆爪前距指定落點 (mm)':ev.get('release_slot_error_mm'),
                    'Oreo FP 中心誤差 (mm)':extra.get('initial_center_error_mm'),
                    'Oreo FP 推論 (s)':cookie.get('pose_s'),'Oreo 抓姿分支':cookie.get('selected',{}).get('source'),
                    'Oreo cuMotion 請求':len(second_calls),'Oreo 規劃檢查樣本':cookie.get('planning',{}).get('mesh_samples'),
                    'Oreo 提起 (mm)':extra.get('lift_mm'),'Oreo 距指定落點 (mm)':extra.get('slot_xy_error_mm'),
                    'Oreo 內壁餘隙 (mm)':extra.get('min_wall_clearance_mm'),
                    '取放 Oreo 期間水瓶最大位移 (mm)':ev.get('bottle_motion_during_oreo_mm'),
                    '取放水瓶期間 Oreo 最大位移 (mm)':extra.get('oreo_motion_during_bottle_mm'),
                    'Oreo 末秒最大位移 (mm)':extra.get('last_second_motion_mm'),
                    '中止原因':r.get('error','').strip().split('RuntimeError: ')[-1][-250:]})
        rows.append({k:round(val,5) if isinstance(val,float) else val for k,val in row.items()})
        reports.append(dict(folder=folder.name,**r))
        if (folder/'trace.json').exists():
            trace=json.loads((folder/'trace.json').read_text())
            xyz=np.load(folder/'measured_tcp.npy')
            for i,s in enumerate(trace):
                box=s.get('oreo',{})
                frames.append([folder.name,r['seed'],s['t_s'],s['phase'],s['gap_m'],*s['p'],*s['wxyz'],*xyz[i],*s['q'],
                               *box.get('p',[None]*3),*box.get('wxyz',[None]*4)])
        video=folder/'T701-Bottle.mp4'
        if not video.exists():
            raise FileNotFoundError(video)
        if r['status']=='passed':
            videos.append(video.relative_to(root).as_posix())
    if not rows:
        raise RuntimeError('No completed attempts')
    summary = dict(attempts=len(rows),passed=sum(r['status']=='passed' for r in reports),
                   capture_only=captures,
                   assumptions=['simulated aligned head RGB-D','T701 parallel gripper',
                                'horizontal circular barrel on a known table','known basket pose and dimensions'],
                   trials=reports)
    (root/'validation.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    with (root/'validation.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    with (root/'timeseries.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['trial','seed','t_s','phase','gap_m','bottle_x_m','bottle_y_m','bottle_z_m',
                    'qw','qx','qy','qz','tcp_x_m','tcp_y_m','tcp_z_m']+['j%d_rad'%i for i in range(1,8)]+
                   ['oreo_x_m','oreo_y_m','oreo_z_m','oreo_qw','oreo_qx','oreo_qy','oreo_qz'])
        w.writerows(frames)
    (root/'videos.txt').write_text(''.join("file '"+name+"'\n" for name in videos),encoding='utf8')
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0',
                    '-i','videos.txt','-c','copy','-movflags','+faststart','T701-Bottle-All.mp4'],cwd=root,check=True)
    with zipfile.ZipFile(root/'T701-Bottle-Data.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['validation.csv','validation.json','timeseries.csv','test-results-full.txt',
                     'ik-comparison.json','ik-comparison.csv']:
            if (root/name).exists():
                z.write(root/name,name)
        for r in reports:
            folder=root/r['folder']
            for pattern in ['capture/*.png','capture/*.npz','capture/grounded/*','capture/cloud.ply',
                            '*.json','*.jsonl','*.log','selected.jpg','result.jpg','lifted.jpg','foundationpose.jpg',
                            'pose/report.json','oreo/*.json','oreo/*.jsonl']:
                for path in folder.glob(pattern):
                    z.write(path,path.relative_to(root))
    print(summary['passed'],'/',summary['attempts'],'passed',len(frames),'samples')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    aggregate(p.parse_args().root)
