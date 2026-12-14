"""Add measured results and a final close-up to the actual stacking video."""
from pathlib import Path
import json,subprocess,hashlib,html
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];base=ROOT/'outputs/snack-stacking'
passed=[]
for folder in sorted(base.glob('trial-*')):
    if (folder/'stacking_report.json').exists():
        report=json.loads((folder/'stacking_report.json').read_text())
        if report['status']=='passed':passed.append((folder,report))
if not passed:raise SystemExit('No successful physical stack to package')
p,r=passed[-1];e=r['evaluation'];source=p/'t701_snack_stacking.mp4';target=base/'T701_stacking_demo.mp4'
trace=np.load(p/'joint_targets.npz')['trace'];splits=np.r_[0,np.flatnonzero(np.diff(trace[:,0])>.2)+1,len(trace)]
plans=json.loads((p/'direct_plans.json').read_text())
assert len(splits)-1==len(plans)
groups=[{'phase':plan['phase'],'begin':float(trace[splits[i],0]),'end':float(trace[splits[i+1]-1,0])} for i,plan in enumerate(plans)]
capture_time=json.loads((p/'capture/calibration.json').read_text())['capture_simulation_s']
first_time=capture_time+1/60
labels={'pick_approach':'模型選中抓法，cuMotion 接近','pick_descend':'對準 Oreo 下降','pick_close':'閉爪，PhysX 接觸抓取',
        'pick_lift':'實際抬起上盒','stack_transfer':'依底盒姿態對齊並移動','stack_lower':'往支撐表面慢速降低',
        'stack_release':'鬆爪，讓上盒由底盒支撐','stack_retreat':'退出夾爪','park':'手臂退回，驗證放手後穩定'}
fonts={n:ImageFont.truetype('C:/Windows/Fonts/msjh.ttc',n) for n in (23,26,31)}
def caption(im,t,xy,size=26,color=(240,245,250)):
    d=ImageDraw.Draw(im);bb=d.multiline_textbbox(xy,t,font=fonts[size],spacing=7)
    d.rectangle((bb[0]-10,bb[1]-6,bb[2]+10,bb[3]+6),fill=(17,22,28));d.multiline_text(xy,t,font=fonts[size],fill=color,spacing=7)
cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));w=int(cap.get(3));h=int(cap.get(4))
ff=subprocess.Popen(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],stdin=subprocess.PIPE)
final=Image.open(p/'phase_observations/park/overview.png').convert('RGB')
# Projection from the measured support pose determines the close-up ROI.
import sys
sys.path.insert(0,str(ROOT))
from t701_pick.geometry import optical_pose
cam=optical_pose([1.25,-.85,1.05],[.18,0,.30]);K=np.array([[600,0,400],[0,600,300],[0,0,1]])
measured=np.array(r['objects'][r['bottom_object']]['world_from_object'])[:3,3]+[0,0,.016]
c=np.linalg.inv(cam)@np.r_[measured,1];uv=K@c[:3];u,v=uv[:2]/uv[2]
zoom=final.crop((int(u)-65,int(v)-65,int(u)+65,int(v)+65)).resize((330,330),Image.Resampling.LANCZOS)
Image.Image.save(zoom,base/'stack_closeup.png')
end_park=groups[-1]['end'];i=0
while True:
    ok,bgr=cap.read()
    if not ok:break
    im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));sim=first_time+i/fps
    current=next((g for j,g in enumerate(groups) if g['begin']-1/60<=sim<(groups[j+1]['begin']-1/60 if j+1<len(groups) else 1e9)),None)
    if current:
        caption(im,labels[current['phase']],(48,166),26,(118,225,30))
    elif sim<first_time+2.5:
        caption(im,'FoundationStereo：雙目深度',(48,166),26,(118,225,30))
    elif sim<first_time+4.0:
        caption(im,'FoundationPose：兩盒 6DoF',(48,166),26,(118,225,30))
    else:
        caption(im,'GraspGen-X：候選與選中抓法',(48,166),26,(118,225,30))
    if sim>end_park+2.5:
        caption(im,'Oreo 在上 / 洋芋片盒在下',(48,215),31,(118,225,30))
        caption(im,f"XY 誤差 {e['xy_error_m']*1000:.3f} mm   支撐重疊 {e['overlap_fraction']*100:.2f}%",(48,271),26)
        caption(im,'鬆爪、退回後：3 秒穩定檢查通過',(48,320),26)
        im.paste(zoom,(940,690));caption(im,'完成影像局部放大',(948,650),23)
        if i==count-2:im.save(base/'review_final.png')
    ff.stdin.write(np.asarray(im).tobytes());i+=1
cap.release();ff.stdin.close()
if ff.wait():raise RuntimeError('Movie encoding failed')
assert i==count
validation=json.loads((base/'validation.json').read_text())
meta={'source_attempt':p.name,'source_video':str(source),'review_video':str(target),'frames':i,'fps':fps,'duration_s':i/fps,
      'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'phase_groups':groups,'all_attempt_count':len(validation['attempts']),
      'successful_attempt_count':validation['passed'],'evaluation':e}
(base/'review_manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
rows=''.join('<tr>'+''.join('<td>'+html.escape(str(a.get(k,'')))+'</td>' for k in ('trial','status','top','bottom','xy_error_mm','overlap_percent','failure'))+'</tr>' for a in validation['attempts'])
page=f'''<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>T701 餅乾盒堆疊驗證</title>
<style>body{{background:#11161c;color:#eef3f6;font:18px "Microsoft JhengHei",sans-serif;max-width:1250px;margin:36px auto;padding:0 24px}}h1,strong,a{{color:#9bd327}}video{{width:100%}}table{{width:100%;border-collapse:collapse;margin:24px 0}}td,th{{padding:12px;border:1px solid #48505b;text-align:left}}img{{max-width:100%}}</style>
<h1>T701 實際接觸堆疊</h1><p>Oreo 在上，洋芋片盒在下。沿用 FoundationStereo、FoundationPose、GraspGen-X、cuMotion 與 PhysX。</p>
<video controls preload="metadata" poster="review_final.png" src="T701_stacking_demo.mp4"></video>
<p><strong>本次成功案例</strong>：XY 中心誤差 {e['xy_error_m']*1000:.3f} mm，支撐面投影重疊 {e['overlap_fraction']*100:.2f}%，鬆爪與退回後 3 秒穩定檢查通過。</p>
<p>共 {len(validation['attempts'])} 次開發嘗試，其中 {validation['passed']} 次成功。第一輪因抓取 IK 不可達停止；第二輪將起始位置向外移 3 cm 後成功。這是單一成功配置的模擬驗證。</p>
<table><tr><th>嘗試</th><th>結果</th><th>上盒</th><th>底盒</th><th>XY mm</th><th>重疊 %</th><th>失敗原因</th></tr>{rows}</table>
<p><a href="validation.csv">全部驗證 CSV</a>　<a href="validation.json">全部驗證 JSON</a>　<a href="{p.name}/stacking_report.json">成功案例完整報告</a></p>
<p>理想模擬 D435i／D405 相機，受控包裝辨識，未驗證實機或遮擋泛化。模型姿態與放置目標均使用相機估測，物體真值只作事後驗證，沒有物理焊接或物件傳送。</p></html>'''
(base/'review.html').write_text(page,encoding='utf-8')
print(json.dumps({k:meta[k] for k in ['source_attempt','duration_s','frames','review_video','all_attempt_count','successful_attempt_count']},ensure_ascii=False))
