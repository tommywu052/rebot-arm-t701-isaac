"""Build a local, linked validation report for a completed dynamic trial."""
from pathlib import Path
import argparse
import hashlib
from html import escape
import json
import subprocess
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.dynamic_review_video import make_highlight,stamp
from scripts.evaluate_dynamic_sorting import audit,read,table


def chart(paths, post):
    before,after=[np.asarray(paths[k])*1000 for k in ('old_tcp','new_tcp')]
    center=np.asarray(post['position'])*1000
    size=np.asarray(post['size'])*1000
    pair=np.vstack([before,after,center])
    low,high=pair.min(0),pair.max(0)
    mid=(high+low)/2
    scale=min(430/(high[0]-low[0]+35),250/(high[1]-low[1]+35))
    def xy(point):
        return 250+(point[0]-mid[0])*scale,173-(point[1]-mid[1])*scale
    def points(arr):
        return ' '.join(f'{x:.2f},{y:.2f}' for x,y in arr)
    cx,cy=xy(center)
    width,height=size[:2]*scale
    axis_min=min(before[:,2].min(),after[:,2].min(),center[2]+size[2]/2)-10
    axis_max=high[2]+12
    def altitude(z):
        return 296-(z-axis_min)*230/(axis_max-axis_min)
    content=['<svg viewBox="0 0 1000 356" role="img" aria-label="兩條規劃路徑俯視圖與 TCP 高度">',
             '<text x="20" y="30">桌面俯視　·　TCP 規劃路徑</text>',
             '<text x="538" y="30">沿途高度　·　TCP Z（mm）</text>',
             f'<rect x="{cx-width/2}" y="{cy-height/2}" width="{width}" height="{height}" fill="#ffc353" opacity=".8"/>']
    for z in np.linspace(axis_min,axis_max,5):
        y=altitude(z)
        content.append(f'<path d="M600 {y} H978" stroke="#36424f"/><text x="545" y="{y+5}">{z:.0f}</text>')
    for arr,color,dash in [(before,'#ff796e','7 6'),(after,'#50d7f5','none')]:
        top=points(map(xy,arr))
        vertical=points(zip(np.linspace(600,978,len(arr)),altitude(arr[:,2])))
        for coords in (top,vertical):
            content.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="3.5" stroke-dasharray="{dash}" fill="none"/>')
    for point,title in zip((after[0],after[-1]),('取物','放置')):
        x,y=xy(point)
        content.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#50d7f5"/><text x="{x+9}" y="{y+6}">{title}</text>')
    content.append('<text x="22" y="339" style="fill:#ffc353">■ 新增柱體</text><text x="148" y="339" style="fill:#ff796e">┄ 舊路徑，未執行</text><text x="339" y="339" style="fill:#50d7f5">━ 新路徑</text><text x="593" y="339">起點</text><text x="938" y="339">終點</text></svg>')
    return ''.join(content)


def page(folder,out,result,r,highlight):
    s=result['summary']
    e=result['obstacle']
    m=result['shift']
    only=next(x for x in result['recovery'] if x['decision']=='path_blocked')
    path=r['objects'][only['object']]['plan_revalidation']
    target=next(x for x in result['items'] if x['object']==m['object'])
    report=read(folder/'overview_review_transform.json')
    timeline=''.join(f"""<button data-file="short" data-start="{c['highlight_s']}">{stamp(c['highlight_s'])}　{escape(c['title'])}</button>""" for c in highlight['chapters'])
    d={'revalidated':'路徑複查','source_shift':'重新定位及規劃','path_blocked':'避障重規劃'}
    rows=''
    for row in result['items']:
        t=row['decision_video_s']
        side='左' if row['arm']=='left' else '右'
        success='通過' if row['passed'] else '未通過'
        rows+=f"""<tr><td><button data-file="full" data-start="{t:.3f}">{stamp(t)} ▶</button></td>
        <td>{row['object']}</td><td>{side}</td><td>{d[row['decision']]}</td><td>{row['grasp'].upper()}</td>
        <td>{row['xy_error_mm']:.3f}</td><td>{success}</td></tr>"""
    entries={'items.csv':'逐件結果','updates.csv':'每次地圖更新','recovery.csv':'新舊路徑檢查','obstacle.csv':'新增障礙柱',
             'shift.csv':'餅乾盒位移','validation.json':'完整指標','attempts.csv':'各輪紀錄','highlight.json':'剪輯來源',
             'validation.csv':'跨輪逐件結果','mapping_validation.csv':'障礙物量測','distractors.csv':'紅藍方塊',
             '../'+folder.name+'/perception_validation.csv':'開場 6DoF 誤差','../'+folder.name+'/avoidance_comparison.csv':'關節直線對照',
             '../'+folder.name+'/sorting_report.json':'原始報告','../'+folder.name+'/fusion/updates.jsonl':'建圖紀錄'}
    perception=''
    if 'perception' in r:
        metrics=read(out/'grounded/metrics.json')
        pose=read(folder/'perception_validation.json')
        entries.update({'grounded/frames.csv':'各幀偵測結果','grounded/instances.csv':'逐件模型結果',
                        'grounded/metrics.json':'遮罩指標','../'+folder.name+'/capture/grounded/predictions.json':'模型與提示詞'})
        gallery=''
        for stage,caption in [('capture','開場'),('reobservations/'+r['completed'][-1],'最後一次放置後')]:
            src='../'+folder.name+'/'+stage+'/grounded/overlay.png'
            gallery+=f'<section><h3>{caption}</h3><a href="{src}"><img width="100%" src="{src}" alt="{caption}的頭部 RGB 偵測結果"></a></section>'
        perception=f'''<h2>Grounding DINO 和 SAM 2.1 如何辨識同一批物件</h2>
<p>模型只接收頭部 RGB。文字提示決定可辨識的類別，Grounding DINO 給出偵測框與分數，SAM 2.1 為每個框產生遮罩。取得遮罩後才用深度計算關聯位置及估測 6DoF。可點選下圖查看原圖。</p>
<div class="cols">{gallery}</div>
<p>同一輪 {metrics['frames']} 張影像中，框與模擬物件投影的 IoU 至少 0.5 且類別相符的觀測為 <b>{metrics['matched']}/{metrics['expected']}</b>，另有 {metrics['false_positive']} 個多餘的框。遮罩與幾何投影輪廓的平均 IoU 為 {metrics['mean_mask_hull_iou']:.3f}。開場 FoundationPose 平均位置誤差 {pose['mean_translation_error_mm']:.2f} mm。</p>
<small>投影輪廓忽略遮擋，放置後以最終穩定位置近似。框旁數字為模型分數。重複觀測沿用同一組物件，尚無新包裝的成功率資料。相機畫面中的編號依當幀排序，執行器另行關聯物件身分。</small>'''
    links=''.join(f'<a href="{url}">{label} ↗</a>' for url,label in entries.items() if (out/url).exists())
    ok='驗證通過' if s['validated'] else '驗證未通過'
    confirmed=f"{e['confirm_delay_sim_s']:.2f} 秒" if e['confirm_delay_sim_s'] is not None else '未確認'
    contrast=''
    if (out/'comparison.json').exists():
        name=read(out/'comparison.json')['sources'][0]['trial']
        contrast=f'''<h2>與 {name} 漏檢案例對照</h2>
<p>兩輪按第一個綠方塊的搬運起點對齊。左側舊版 ESDF 量到新柱，但細柱表面的體素數未通過外框篩選，舊路徑因此被沿用。右側改用已過濾的深度點確認柱身，再檢查搬運計畫。</p>
<video controls preload="metadata" playsinline src="T701_obstacle_comparison.mp4"></video>
<small>搬運關鍵區間以半速播放，左側停止後保留末幀。<a href="../{name}/missed_post.json">失敗診斷</a> <a href="../{name}/t701_multi_object_sorting.mp4">失敗輪原片</a></small>'''
    h=f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>T701 動態場景分類驗證</title>
<style>
*{{box-sizing:border-box}}body{{margin:auto;max-width:1260px;padding:36px 4vw 80px;background:#101418;color:#f1f4f7;font:16px/1.65 system-ui,"Microsoft JhengHei",sans-serif}}h1{{font-size:clamp(24px,3vw,38px);letter-spacing:.02em;margin:8px 0 18px}}h2{{font-size:23px;margin:35px 0 10px}}h3{{font-size:19px;margin:12px 0}}header,b,strong{{color:#a4db52}}header{{letter-spacing:.1em;font-weight:650}}a{{color:#a9dbff;text-decoration:none;display:inline-block;margin-right:1em}}button{{border:1px solid #445362;background:#1e2833;color:#ddebff;padding:8px 13px;font:inherit;border-radius:6px;cursor:pointer}}button:hover,button:focus{{border-color:#a4db52;color:#a4db52}}video{{width:100%;background:#090b10;border-radius:10px;display:block}}nav{{display:flex;gap:7px;flex-wrap:wrap;margin:12px 0}}.cols{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}section,svg{{background:#192128;padding:20px;border-radius:10px}}svg{{width:100%;padding:8px;margin-top:18px}}text{{fill:#dfe8ee;font-size:17px}}p{{color:#c1cdda;margin:8px 0}}small{{font-size:14px;color:#b2c4d7}}.table{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap}}th,td{{text-align:left;padding:9px;border-bottom:1px solid #32404a}}td button{{padding:4px 10px}}th{{color:#b1c2d1}}.stat{{display:flex;flex-wrap:wrap;gap:20px;justify-content:space-between;border-block:1px solid #39434e;margin:0 0 18px;padding:12px 0}}.stat strong{{font-size:25px;margin-right:5px}}@media(max-width:750px){{.cols{{grid-template-columns:1fr}}body{{padding:18px 3vw}}.stat strong{{font-size:21px}}}}
</style>
<header>T701　/　ISAAC SIM　/　{folder.name.upper()}　·　{ok}</header>
<h1>取放途中新增障礙柱、移動餅乾盒，雙臂如何繼續分類？</h1>
<div class="stat"><span><strong>{s['physical_placements']}/10</strong>正確入盤</span><span><strong>{s['motion_updates']}</strong>次動作中建圖</span><span><strong>{s['park_updates']}</strong>次三視角複查</span><span><strong>{len(s['replanned'])}</strong>件重新規劃</span><span><strong>{s['xy_mean_mm']:.2f} mm</strong>平均落盤誤差</span></div>
<video id="player" controls preload="metadata" playsinline src="{highlight['video']}"></video>
<nav><button data-file="full" data-start="0">完整影片　{stamp(s['video_s'])}</button><button data-file="short" data-start="0">精華　{stamp(highlight['seconds'])}</button></nav>
<nav>{timeline}</nav><small>章節按鈕播放精華片段。下表的時間會跳至完整影片。影像為模擬時間，推論、建圖及規劃時會暫停模擬。</small>
{perception}
<h2>兩次場景變化</h2><div class="cols">
<section><h3>01　新柱擋住原搬運路徑</h3><p>左臂作業時，測試程式在右側加入柱體。頭部深度連續確認新增物件耗時 <b>{confirmed}</b>（模擬時間）。回待機時由三相機掃描，障礙柱從 {e['old_count']} 根增至 {e['new_count']} 根。</p>
<p>新柱中心 XY 量測誤差 {e['xy_error_mm']:.2f} mm。離線檢查舊搬運路徑，碰撞對為 <b>{escape(only['old_first_pair'])}</b>。新搬運路徑有 {only['new_checked_states']} 個狀態通過幾何檢查。</p></section>
<section><h3>02　待取 Oreo 被移位</h3><p>右臂搬運期間，測試程式移動尚未抓取的第二盒 Oreo。模擬真值位移 <b>{m['actual_xy_shift_mm']:.2f} mm</b>，FoundationPose 量到 {m['measured_xy_shift_mm']:.2f} mm。新姿態的位置誤差為 {m['pose_xyz_error_mm']:.2f} mm。</p>
<p>由新點雲產生 {m['candidates']} 組抓姿，選用 {target['grasp'].upper()} 分支。舊抓姿失效後，重新檢查取放端與整條路徑，落盤 XY 誤差 {target['xy_error_mm']:.2f} mm。</p></section></div>
{chart(path,r['evaluation_only_disturbances']['post'])}
<p>圖中為規劃的工具中心（TCP）取樣。碰撞檢查包含機器人、夾爪與負載。高度圖以路徑取樣序號對齊，橫軸不代表經過時間。</p>
{contrast}
<h2>十件物品逐件核對</h2><div class="table"><table><thead><tr><th>原片</th><th>物件</th><th>手臂</th><th>決策</th><th>抓姿來源</th><th>XY（mm）</th><th>提起及入盤</th></tr></thead><tbody>{rows}</tbody></table></div>
<h2>驗證範圍</h2>
<p>共 {s['gripper_and_payload_samples']:,} 筆執行取樣。新增柱體從出現時刻才納入事後檢查，攜帶物與柱體重疊 {s['payload_intersections']} 筆。紅、藍方塊位移分別為 {s['distractors']['red_01']['displacement_mm']:.3f} 與 {s['distractors']['blue_01']['displacement_mm']:.3f} mm。</p>
<p>動作中約每秒一次使用頭部 RGB-D 建圖，三幀為一個融合視窗。回到待機位時加入雙腕深度，重新掃描待取物件。更新一次的主機耗時中位數為 {s['motion_update_median_wall_s']:.3f} 秒。兩次干擾都發生在另一側手臂作業時。這輪驗證物件間的自動恢復，未測試物體突然切入當前手臂路徑的即時煞停，未觀測區亦未驗證。所有相機及物理取放皆為模擬。</p>
<h2>可下載的驗證資料</h2><nav>{links}</nav>
<script>
const v=document.getElementById("player"),sources={{short:"{highlight['video']}",full:"../{folder.name}/{report['output']}"}};
document.querySelectorAll("button[data-file]").forEach(b=>b.onclick=()=>{{
const src=sources[b.dataset.file],go=()=>{{v.currentTime=Number(b.dataset.start);v.play().catch(()=>{{}})}};
if(v.getAttribute("src")!==src){{v.addEventListener("loadedmetadata",go,{{once:true}});v.src=src;v.load()}}else go();
v.scrollIntoView({{behavior:"smooth",block:"center"}})
}})
</script></html>"""
    (out/'review.html').write_text(h,encoding='utf8')


def build(folder):
    folder=folder.resolve()
    out=folder.parent/('dynamic-review-'+folder.name.split('-')[-1])
    out.mkdir(exist_ok=True)
    report=read(folder/'sorting_report.json')
    result=audit(folder,out)
    if 'perception' in report:
        from scripts.evaluate_grounded_sam2 import evaluate
        (out/'grounded').mkdir(exist_ok=True)
        evaluate(folder,out/'grounded')
    # All attempts are preserved independently of the successful run.
    history=[]
    validation=[]
    for path in sorted(folder.parent.glob('*/sorting_report.json')):
        row=read(path)
        history.append(dict(attempt=path.parent.name,status=row['status'],preflight=len(row.get('whole_task_plan',{})),
                       lifted=sum(bool(x.get('physical_lifted')) for x in row.get('objects',{}).values()),
                       completed=len(row.get('completed',[])),placed=row.get('placed_count'),live='dynamic' in row,
                       reason=row.get('error',row.get('stop_reason',''))[:400]))
        for name,obj in row.get('objects',{}).items():
            ev=obj.get('evaluation',{})
            validation.append(dict(attempt=path.parent.name,status=row['status'],object=name,arm=obj.get('arm'),
                lifted=obj.get('physical_lifted'),inside=ev.get('inside_matching_tray'),xy_error_mm=ev.get('xy_error_mm'),
                passed=ev.get('passed'),replanned=obj.get('plan_revalidation',{}).get('replanned')))
    table(out/'attempts.csv',history)
    table(out/'validation.csv',validation)
    table(out/'final_validation.csv',result['items'])
    table(out/'distractors.csv',[dict(object=n,**v) for n,v in result['summary']['distractors'].items()])
    scans=report['dynamic']['scans']
    columns=[]
    for scan in [dict(time_s=0,obstacles=report['nvblox']['mapped_obstacles'],frame=0)]+scans:
        post=report['evaluation_only_disturbances']['post']
        targets=report['evaluation_only_unknown_obstacle_configuration']+([post] if scan['time_s']>=post['time_s'] else [])
        for gt in targets:
            obs=min(scan['obstacles'],key=lambda item:np.linalg.norm(np.subtract(item['position'],gt['position'])))
            offset=np.subtract(obs['position'],gt['position'])
            margin=np.subtract(obs['size'],gt['size'])/2-abs(offset)
            columns.append(dict(frame=scan['frame'],object=gt['name'],observed=obs['name'],
                           center_error_xy_mm=np.linalg.norm(offset[:2])*1000,contains_truth=bool(np.all(margin>=-1e-6))))
    table(out/'mapping_validation.csv',columns)
    highlight=make_highlight(folder,out,result,report)
    failures=sorted(folder.parent.glob('attempt-*/missed_post.json'))
    if failures and result['summary']['validated']:
        prior=failures[-1].parent
        if read(prior/'sorting_report.json')['evaluation_only_disturbances']['post']['position']==report['evaluation_only_disturbances']['post']['position']:
            from scripts.compare_dynamic_transfer import compare
            compare(prior,folder,out)
    page(folder,out,result,report,highlight)
    files=[x for x in out.iterdir() if x.is_file() and x.name!='sha256.json']
    files.append(folder/'t701_multi_object_sorting_overview.mp4')
    (out/'sha256.json').write_text(json.dumps({x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in files},indent=2))
    print(str(out/'review.html'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    build(parser.parse_args().folder)
