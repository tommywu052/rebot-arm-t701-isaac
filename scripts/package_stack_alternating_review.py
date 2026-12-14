"""Review the declared random alternating cases without hiding failed attempts."""
from pathlib import Path
import json,csv,subprocess,hashlib,html,sys
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from t701_pick.geometry import optical_pose
base=ROOT/'outputs/snack-stacking';out=base/'alternating-random-review';out.mkdir(exist_ok=True)
protocol=json.loads((base/'alternating_random_protocol.json').read_text());cases=protocol['cases']
name={'oreo':'Oreo','chips':'洋芋片盒'}
fonts={n:ImageFont.truetype('C:/Windows/Fonts/msjh.ttc',n) for n in (22,24,27,30)}
def text(im,t,x,y,size=24,color=(240,245,250)):
    d=ImageDraw.Draw(im);bb=d.multiline_textbbox((x,y),t,font=fonts[size],spacing=6)
    d.rectangle((bb[0]-9,bb[1]-5,bb[2]+9,bb[3]+5),fill=(17,22,28));d.multiline_text((x,y),t,font=fonts[size],fill=color,spacing=6)
def phase_groups(p):
    tr=np.load(p/'joint_targets.npz')['trace'];indices=np.r_[0,np.flatnonzero(np.diff(tr[:,0])>.2)+1,len(tr)]
    plans=json.loads((p/'direct_plans.json').read_text());assert len(plans)==len(indices)-1
    return [{'phase':v['phase'],'begin':float(tr[indices[i],0]),'end':float(tr[indices[i+1]-1,0])} for i,v in enumerate(plans)]
all_attempts=[];selected=[]
for case in cases:
    matches=[]
    for folder in sorted(base.glob('trial-*')):
        path=folder/'stacking_report.json'
        if not path.exists():continue
        r=json.loads(path.read_text())
        if r['seed']!=case['seed'] or r['top_object']!=case['top']:continue
        assert r.get('initial_scene_configuration',{}).get('randomized'),folder
        cfg=r['initial_scene_configuration'];declared=protocol['sampled_layouts'][case['case_id']]
        assert cfg==declared,'A retry must preserve the original random layout'
        e=r.get('evaluation',{})
        row={'case_id':case['case_id'],'trial':folder.name,'seed':r['seed'],'status':r['status'],
             'top':r['top_object'],'bottom':r['bottom_object'],'top_xy_m':cfg['top_xy'],'bottom_xy_m':cfg['bottom_xy'],
             'oreo_yaw_deg':r['yaw_degrees'][0],'chips_yaw_deg':r['yaw_degrees'][1],
             'xy_error_mm':e['xy_error_m']*1000 if e else None,'overlap_percent':e['overlap_fraction']*100 if e else None,
             'yaw_error_deg':e.get('yaw_error_deg'),'support_gap_mm':e['support_gap_m']*1000 if e else None,
             'max_stability_drift_mm':max(e['max_position_drift_m'].values())*1000 if e else None,
             'physical_lift':r.get('physical_lifted',False),'native_calls':r.get('planning',{}).get('native_calls',0),
             'runtime_mesh_checks':r.get('runtime_mesh_checks'),'failure':r.get('error','').split(': [[')[0],
             'source_video':str(folder/'t701_snack_stacking.mp4'),'source_report':str(path)}
        all_attempts.append(row);matches.append((folder,r,row))
    successful=[v for v in matches if v[1]['status']=='passed']
    if not successful:raise RuntimeError('No successful executed result for '+case['case_id'])
    selected.append(successful[-1])
assert selected[0][1]['top_object']==selected[1][1]['bottom_object']
green=(118,225,30);movies=[];durations=[]
for round_index,(p,r,row) in enumerate(selected,1):
    e=r['evaluation'];cfg=r['initial_scene_configuration'];groups=phase_groups(p);end_park=groups[-1]['end']
    first=json.loads((p/'capture/calibration.json').read_text())['capture_simulation_s']+1/60
    labels={'pick_approach':'GraspGen-X 選中抓法，cuMotion 接近','pick_descend':f"對準{name[r['top_object']]}下降",
            'pick_close':'閉爪，PhysX 接觸抓取','pick_lift':'實際抬起上盒','stack_transfer':'對齊底盒 XY 與長邊方向',
            'stack_lower':'依底盒支撐高度慢速降低','stack_release':'鬆爪，由底盒支撐上盒','stack_retreat':'退出夾爪',
            'park':'手臂退回，開始放手後穩定量測'}
    photo=Image.open(p/'phase_observations/park/overview.png').convert('RGB')
    camera=optical_pose([1.25,-.85,1.05],[.18,0,.30]);K=np.array([[600,0,400],[0,600,300],[0,0,1.]])
    target=np.array(r['objects'][r['bottom_object']]['world_from_object'])[:3,3]+[0,0,.016]
    c=np.linalg.inv(camera)@np.r_[target,1];uv=K@c[:3];u,v=uv[:2]/uv[2]
    zoom=photo.crop((int(u)-65,int(v)-65,int(u)+65,int(v)+65)).resize((330,330),Image.Resampling.LANCZOS)
    zoom.save(out/f'round-{round_index}-stack.png')
    movie=out/f'round-{round_index}.mp4';movies.append(movie)
    cap=cv2.VideoCapture(str(p/'t701_snack_stacking.mp4'));fps=cap.get(cv2.CAP_PROP_FPS);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert fps==15 and int(cap.get(3))==1920 and int(cap.get(4))==1080
    ff=subprocess.Popen(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],stdin=subprocess.PIPE)
    i=0
    while True:
        ok,bgr=cap.read()
        if not ok:break
        im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));sim=first+i/fps
        # The source has an overview-led layout and calibrated model overlays.
        ImageDraw.Draw(im).rectangle((0,0,1920,49),fill=(17,22,28))
        text(im,f"第 {round_index} 回合：{name[r['top_object']]}在上 / {name[r['bottom_object']]}在下",24,9,30)
        text(im,f"隨機 seed {r['seed']}",1320,12,24,green)
        current=next((g for j,g in enumerate(groups) if g['begin']-1/60<=sim<(groups[j+1]['begin']-1/60 if j+1<len(groups) else 1e9)),None)
        if current:text(im,labels[current['phase']],48,165,27,green)
        else:
            stage='FoundationStereo 雙目深度' if sim<first+2.5 else 'FoundationPose 兩盒姿態' if sim<first+4. else 'GraspGen-X 候選與選中 TCP'
            text(im,stage,48,165,27,green)
            text(im,'起始位置隨機取樣（公尺），控制仍使用視覺估測',48,215,24)
            for j,(role,xy) in enumerate([('上盒',cfg['top_xy']),('底盒',cfg['bottom_xy'])]):
                text(im,f'{role} XY = ({xy[0]:.3f}, {xy[1]:.3f})',48,258+j*40,24)
            text(im,f"Oreo yaw {r['yaw_degrees'][0]:.1f}° / 洋芋片 yaw {r['yaw_degrees'][1]:.1f}°",48,342,24)
        if sim>end_park+2.5:
            im.paste(zoom,(940,690));text(im,'實際完成影像局部放大',940,650,22)
        if sim>end_park+5.5:
            text(im,'PASS：鬆爪、退回後，3 秒穩定檢查通過',48,215,27,green)
            text(im,f"XY 誤差 {e['xy_error_m']*1000:.3f} mm / 支撐重疊 {e['overlap_fraction']*100:.2f}%",48,266,27)
        if i==n-2:im.save(out/f'round-{round_index}-final.png')
        ff.stdin.write(np.asarray(im).tobytes());i+=1
    cap.release();ff.stdin.close()
    if ff.wait():raise RuntimeError('Video encoding failed')
    assert i==n;durations.append(n/fps);print('PACKAGED '+p.name,flush=True)
concat=out/'concat.txt';concat.write_text(''.join("file '"+m.name+"'\n" for m in movies),encoding='utf8')
final=out/'T701_random_alternating_stacks.mp4'
subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','concat','-safe','0','-i',str(concat),'-c','copy','-movflags','+faststart',str(final)],check=True)
with (out/'validation.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,list(all_attempts[0]));w.writeheader()
    w.writerows({k:json.dumps(v) if k in ('top_xy_m','bottom_xy_m') else v for k,v in row.items()} for row in all_attempts)
manifest={'case_count':2,'successful_cases':2,'attempt_count':len(all_attempts),'selected_trials':[p.name for p,_,_ in selected],
          'attempts':all_attempts,'duration_s':sum(durations),'rounds':[{'trial':p.name,'start_s':sum(durations[:i]),'duration_s':durations[i],
          'report':r,'video_sha256':hashlib.sha256(movies[i].read_bytes()).hexdigest()} for i,(p,r,_) in enumerate(selected)],
          'video':str(final),'sha256':hashlib.sha256(final.read_bytes()).hexdigest(),'protocol':protocol}
(out/'validation.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
lines=['# 隨機擺放、上下交替堆疊：兩回合','',f'完成 2 個預先宣告的隨機配置，共 {len(all_attempts)} 次執行嘗試。','',
       '| 回合 | 成功執行 | 上 / 下 | XY 誤差 mm | 支撐重疊 % | 偏航誤差 ° | 3 秒穩定 |','|---|---|---|---:|---:|---:|---|']
for i,(p,r,row) in enumerate(selected,1):
    e=r['evaluation'];lines.append(f"| {i} | {p.name} | {name[r['top_object']]} / {name[r['bottom_object']]} | {e['xy_error_m']*1000:.3f} | {e['overlap_fraction']*100:.2f} | {e['yaw_error_deg']:.2f} | 通過 |")
(out/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
table=''.join('<tr><td><a href="../'+row['trial']+'/t701_snack_stacking.mp4">'+row['trial']+'</a></td>'+''.join('<td>'+html.escape('—' if row[k] is None else str(row[k]))+'</td>' for k in ('top','bottom','status','xy_error_mm','overlap_percent','failure'))+'</tr>' for row in all_attempts)
page=f'''<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>T701 隨機交替堆疊兩回合</title><style>body{{background:#11161c;color:#f1f5f8;font:18px "Microsoft JhengHei",sans-serif;max-width:1250px;margin:36px auto;padding:0 24px}}h1,a{{color:#9bd327}}video{{width:100%}}td,th{{padding:12px;border:1px solid #4b5560}}table{{border-collapse:collapse;width:100%}}</style>
<h1>T701 隨機擺放、上下交替堆疊</h1><p>兩回合均使用新影像執行 FoundationStereo、FoundationPose、GraspGen-X 與 cuMotion。第一回合 Oreo 在上，第二回合洋芋片盒在上。</p>
<video controls preload="metadata" poster="round-1-final.png" src="{final.name}"></video><p>共 {len(all_attempts)} 次實際執行，完成兩個配置。位置在左臂驗證區內隨機取樣並排除起始碰撞，模型不讀取擺放座標。固定相機理想模擬，未代表實機或全桌面泛化。</p>
<table><tr><th>執行</th><th>上盒</th><th>底盒</th><th>結果</th><th>XY mm</th><th>支撐 %</th><th>失敗原因</th></tr>{table}</table>
<p><a href="validation.csv">全部嘗試 CSV</a>　<a href="validation.json">資料與隨機配置 JSON</a>　<a href="results.md">摘要</a></p></html>'''
(out/'review.html').write_text(page,encoding='utf8')
print(json.dumps({k:manifest[k] for k in ['case_count','successful_cases','attempt_count','duration_s','selected_trials','video']},ensure_ascii=False))
