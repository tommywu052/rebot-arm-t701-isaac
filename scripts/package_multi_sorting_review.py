"""Package actual attempts, per-object measurements and playable local video."""
from pathlib import Path
import csv,json,shutil,hashlib,subprocess,math,sys,html as html_lib
ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'outputs/multi-object-sorting'
if len(sys.argv)==3 and sys.argv[1]=='--dynamic':
    sys.path.insert(0,str(ROOT))
    from scripts.package_dynamic_review import build
    build(Path(sys.argv[2]))
    raise SystemExit(0)
out=base/'review';out.mkdir(exist_ok=True)
attempts=[];rows=[];attempt_rows=[]
for path in sorted(base.glob('*/sorting_report.json')):
    if path.parent.name=='review':continue
    report=json.loads(path.read_text());attempts.append({'attempt':path.parent.name,'report':report})
    attempt_rows.append({'attempt':path.parent.name,'status':report['status'],
        'whole_task_preflight_object_count':len(report['whole_task_plan']) if 'whole_task_plan' in report else None,
        'whole_task_preflight_passed':report.get('whole_task_preflight_passed'),
        'actual_lifted_count':sum(bool(o.get('physical_lifted')) for o in report.get('objects',{}).values()),
        'completed_with_reobservation':len(report.get('completed',[])),
        'final_evaluated_passed_count':report.get('placed_count'),
        'scene_geometry_sha256':hashlib.sha256(json.dumps(report.get('initial_scene_configuration',{}),sort_keys=True).encode()).hexdigest(),
        'error':report.get('error',report.get('stop_reason',''))})
    perception_path=path.parent/'perception_validation.json'
    perception_by_name={row['object']:row for row in json.loads(perception_path.read_text())['objects']} if perception_path.exists() else {}
    for name,obj in report.get('objects',{}).items():
        ev=obj.get('evaluation',{});selection=obj.get('grasp_selection',{})
        rows.append({'attempt':path.parent.name,'attempt_status':report['status'],'object':name,
            'category':obj.get('category'),'arm':obj.get('arm'),'tray':obj.get('target_plate'),
            'physical_lifted':obj.get('physical_lifted'),'inside_matching_tray':ev.get('inside_matching_tray'),
            'height_valid':ev.get('height_valid'),'xy_error_mm':ev.get('xy_error_mm'),
            'passed':ev.get('passed'),'candidate_source':selection.get('source'),
            'candidate_confidence':selection.get('confidence'),
            'initial_pose_translation_error_mm':perception_by_name.get(name,{}).get('translation_error_mm'),
            'initial_pose_orientation_error_symmetry_aware_deg':perception_by_name.get(name,{}).get('orientation_error_symmetry_aware_deg'),
            'straight_tcp_intersects_map':obj.get('avoidance',{}).get('straight_tcp_intersects_map'),
            'planned_tcp_min_esdf_m':obj.get('avoidance',{}).get('planned_tcp_min_esdf_m'),
            'error':report.get('error','')})
with (out/'validation.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['attempt']);writer.writeheader();writer.writerows(rows)
with (out/'attempts.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(attempt_rows[0]) if attempt_rows else ['attempt']);writer.writeheader();writer.writerows(attempt_rows)
# Keep the static report tied to a static run. Dynamic trials have their
# own map timeline, time-gated post checks, and separately named report.
passed=[a for a in attempts if a['report']['status']=='passed' and 'dynamic' not in a['report']]
actual=[a for a in attempts if a['attempt'].startswith('attempt-') and a['report'].get('video') and 'dynamic' not in a['report']]
selected=passed[-1] if passed else (actual[-1] if actual else None)
selected_rows=[r for r in rows if selected and r['attempt']==selected['attempt']]
with (out/'final_validation.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['attempt']);writer.writeheader();writer.writerows(selected_rows)
movie=None;probe=None;review_transform=None;has_final_overview=False
if selected:
    source=Path(selected['report']['video']);raw_source=source;movie=out/'T701_multi_object_sorting_demo.mp4'
    transform_file=source.parent/'overview_review_transform.json'
    if transform_file.exists():
        candidate=json.loads(transform_file.read_text());derived=source.parent/candidate['output']
        if candidate['source_sha256']!=hashlib.sha256(source.read_bytes()).hexdigest():raise RuntimeError('Overview transform source mismatch')
        if candidate['output_sha256']!=hashlib.sha256(derived.read_bytes()).hexdigest():raise RuntimeError('Overview transform output mismatch')
        if candidate['source_frames']!=candidate['output_frames']:raise RuntimeError('Overview transform changed frame count')
        source=derived;review_transform=candidate
    shutil.copy2(source,movie)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration:stream=codec_name,width,height','-of','json',str(movie)],text=True))
    subprocess.run(['ffmpeg','-v','error','-i',str(movie),'-f','null','-'],check=True)
    if (source.parent/'final_overview.png').exists():
        shutil.copy2(source.parent/'final_overview.png',out/'final_overview.png');has_final_overview=True
map_report={};distractor_rows=[];obstacle_evaluation={};artifact_links={};mapping_rows=[];perception_report={}
if selected:
    folder=base/selected['attempt'];map_path=folder/'nvblox/report.json'
    if map_path.exists():map_report=json.loads(map_path.read_text())
    if (folder/'perception_validation.json').exists():perception_report=json.loads((folder/'perception_validation.json').read_text())
    obstacle_evaluation=selected['report'].get('unknown_obstacle_evaluation',{})
    for post in selected['report'].get('evaluation_only_unknown_obstacle_configuration',[]):
        mapped=map_report.get('mapped_obstacles',[])
        if not mapped:continue
        measured=min(mapped,key=lambda m:math.dist(m['position'],post['position']))
        low=[c-s/2 for c,s in zip(post['position'],post['size'])];high=[c+s/2 for c,s in zip(post['position'],post['size'])]
        mlow=[c-s/2 for c,s in zip(measured['position'],measured['size'])];mhigh=[c+s/2 for c,s in zip(measured['position'],measured['size'])]
        mapping_rows.append({'object':post['name'],'mapped_object':measured['name'],
            'center_xy_error_mm':1000*math.dist(post['position'][:2],measured['position'][:2]),
            'conservative_box_contains_gt':all(mlow[i]-1e-6<=low[i] and high[i]<=mhigh[i]+1e-6 for i in range(3)),
            'minimum_extra_xy_margin_mm':1000*min([low[i]-mlow[i] for i in (0,1)]+[mhigh[i]-high[i] for i in (0,1)]),
            'extra_top_margin_mm':1000*(mhigh[2]-high[2])})
    for name,value in selected['report'].get('distractor_evaluation',{}).items():
        distractor_rows.append({'attempt':selected['attempt'],'object':name,**value})
    for label,relative in [('互動 3D / ESDF','nvblox/pointcloud/T701_nvblox_3d.html'),
                           ('原始完整視角影片','t701_multi_object_sorting.mp4'),
                           ('Overview 放大處理紀錄','overview_review_transform.json'),
                           ('RGB-D 點雲 PLY','nvblox/pointcloud/scene_rgbd.ply'),
                           ('ESDF 距離點雲 PLY','nvblox/pointcloud/esdf_distance_cloud.ply'),
                           ('ESDF 工作區點雲 PLY','nvblox/pointcloud/esdf_workspace_cloud.ply'),
                           ('nvblox 原始報告','nvblox/report.json'),('避障對照 CSV（直線關節參考未執行）','avoidance_comparison.csv'),
                           ('初始 12 件物品姿態評估 CSV','perception_validation.csv'),
                           ('執行來源與原始結果','sorting_report.json')]:
        if (folder/relative).exists():artifact_links[label]='../'+selected['attempt']+'/'+relative
with (out/'distractors.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=['attempt','object','displacement_mm','left_on_table']);writer.writeheader();writer.writerows(distractor_rows)
with (out/'mapping_validation.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(mapping_rows[0]) if mapping_rows else ['object']);writer.writeheader();writer.writerows(mapping_rows)
result={'task':'10 sorting targets / 4 category-specific trays / red and blue remain on table','selected_attempt':selected['attempt'] if selected else None,
        'video':movie.name if movie else None,'video_probe':probe,
        'video_sha256':hashlib.sha256(movie.read_bytes()).hexdigest() if movie else None,
        'video_review_transform':review_transform,
        'analysis_source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [ROOT/'scripts/evaluate_multi_perception.py',ROOT/'scripts/evaluate_multi_avoidance.py',ROOT/'scripts/polish_multi_sorting_video.py',Path(__file__).resolve()]},
        'all_attempts':attempts,'object_measurements':rows,'nvblox':map_report,
        'selected_object_measurements':selected_rows,
        'unknown_obstacle_evaluation':obstacle_evaluation,'distractor_measurements':distractor_rows,'artifacts':artifact_links,
        'mapping_ground_truth_evaluation_only':mapping_rows,
        'initial_perception_ground_truth_evaluation_only':perception_report,
        'attempt_summary':attempt_rows,
        'attempts_are_development_history_not_identical_statistical_trials':True}
(out/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
perception = selected['report'].get('perception') if selected else None
segmentation = ('Grounding DINO 偵測頭部 RGB 中的物件，SAM 2.1 逐框產生遮罩。'
                if isinstance(perception, dict) and perception.get('detector') == 'Grounding DINO Base'
                else '此歷史輪次以頭部原生 RGB-D 的三維連通性分割物件。' if selected else '')
lines=['# T701 多物件分類展示','', 'Oreo ×3、樂事 ×3、黃色 ×2、綠色 ×2，分入四個對應盤。紅色 ×1、藍色 ×1 留在桌上當干擾物；餅乾與方塊交錯排列。','',
       segmentation+'開場以 FoundationStereo 估算深度，放置後改用原生深度重新觀測。FoundationPose 估算物件姿態，GraspGen-X 產生抓取候選。',
       '三相機深度經 nvblox 建立 TSDF、ESDF 與障礙外框。SDK 檢查 IK，cuMotion 規劃路徑，PhysX 模擬摩擦夾取與分類。',
       '固定盤的位置屬場景校準；辨識與規劃不取用 USD 物件位置。USD 真值僅用於姿態誤差、實際提起、最終位置與障礙物的事後評估。',
       '模擬於模型推論時暫停；影片為模擬時間，非即時處理速度。相機為理想虛擬 D435i/D405 類型，未宣稱硬體校正。',
       '這是已觀測的靜態障礙物展示；未觀測網格採 +1 m，不能宣稱未知空間安全或動態避障。下列各輪包含開發修改，不是相同設定的統計試驗。','', '| Attempt | Status | Whole-task plans | Actual completed | Error (excerpt) |','|---|---|---:|---:|---|']
for a in attempts:
    r=a['report'];error=r.get('error','').replace('|','/').replace('\n',' ')[:180]
    planned=len(r['whole_task_plan']) if 'whole_task_plan' in r else '—'
    lines.append(f"| {a['attempt']} | {r['status']} | {planned} | {r.get('placed_count',len(r.get('completed',[])))} | {error} |")
if selected:
    r=selected['report'];lines+=['',f"展示影片採用 {selected['attempt']}，結果：{r['status']}。",f"原始網格運行檢查：{r.get('runtime_mesh_checks')} 次。",f"原生 cuMotion 規劃呼叫：{r.get('planning',{}).get('native_calls')} 次。"]
    lines += [f"nvblox：體素 {map_report.get('voxel_size_m')} m，觀測體素 {map_report.get('observed_voxels')}，量測障礙物 {len(map_report.get('mapped_obstacles',[]))}。",
              f"ESDF SHA-256：{map_report.get('esdf_sha256')}。",
              f"執行關節紀錄與實際攜帶物的事後障礙物檢查：{obstacle_evaluation.get('passed','未完成')}；樣本數 {obstacle_evaluation.get('pose_trace_samples','未完成')}。這是離散網格／OBB 幾何檢查，不是接觸力測量。"]
    lines += [f"{v['object']} 位移 {v['displacement_mm']:.3f} mm，留在桌上：{v['left_on_table']}。" for v in distractor_rows]
    lines += [f"{v['object']} 建圖中心 XY 誤差 {v['center_xy_error_mm']:.3f} mm；保守外框完整涵蓋實際柱體：{v['conservative_box_contains_gt']}。真值僅作事後評估。" for v in mapping_rows]
    if perception_report:
        lines += [f"初始 12 物件姿態平均位置誤差 {perception_report['mean_translation_error_mm']:.3f} mm，最大 {perception_report['max_translation_error_mm']:.3f} mm；幾何對稱性修正後平均方向誤差 {perception_report['mean_orientation_error_symmetry_aware_deg']:.3f}°。這不是包裝印刷面朝向準確度。"]
    lines += ['',*[f'[{label}]({link})' for label,link in artifact_links.items()]]
    lines += ['', '直線 TCP 參考只檢查工具中心；直線關節參考則檢查同一規劃場景中的整機 CAD，兩者不同。所有參考路徑皆未執行。']
    if review_transform:lines += [f"展示版僅裁切放大 overview；原始與展示版各 {review_transform['output_frames']} 幀，保留頭部強調畫面、三個小視窗與全部時間順序。原始影片另附。"]
(out/'results.md').write_text('\n'.join(lines),encoding='utf-8')
html='''<!doctype html><meta charset="utf-8"><title>T701 多物件分類展示</title>
<style>body{background:#10151b;color:#eee;font:18px sans-serif;margin:30px auto;max-width:1400px}video{width:100%}a{color:#9cdb36}td,th{padding:10px;border:1px solid #445}table{border-collapse:collapse}img{max-width:100%}</style>
<h1>T701 — 交錯擺放、4 類分類盤</h1><p>Oreo ×3 / 樂事 ×3 / 黃 ×2 / 綠 ×2；紅 ×1、藍 ×1 留在桌上</p>
<video controls preload="metadata" src="T701_multi_object_sorting_demo.mp4"></video>
<p><a href="final_validation.csv">本輪抓取驗證 CSV</a> · <a href="distractors.csv">干擾物 CSV</a> · <a href="mapping_validation.csv">建圖驗證 CSV</a> · <a href="validation.json">完整資料 JSON（包含失敗紀錄）</a> · <a href="results.md">結果與限制</a></p>'''
html+='<p><a href="attempts.csv">全部開發輪次：預檢數與實際完成數分開記錄</a> · <a href="validation.csv">全部輪次的物件數據</a></p>'
if selected:
    html+=f"<p>採用 {html_lib.escape(selected['attempt'])}：{html_lib.escape(selected['report']['status'])}。"
    html+=f"nvblox {map_report.get('voxel_size_m',0)*1000:g} mm 體素，{len(map_report.get('mapped_obstacles',[]))} 個量測障礙物。</p>"
    html+='<p>'+' · '.join(f'<a href="{link}">{label}</a>' for label,link in artifact_links.items())+'</p>'
if review_transform:html+='<p>展示版只放大 overview，有效畫面、時間順序與全部幀數保留；原始完整視角另附。</p>'
if has_final_overview:html+='<figure><img src="final_overview.png" alt="最終場景原圖"><figcaption>最終場景原圖：四個分類盤，紅／藍方塊留在桌上。</figcaption></figure>'
html+='<table><tr><th>物件</th><th>對應盤</th><th>實際提起</th><th>在盤內</th><th>XY mm</th><th>通過</th></tr>'
if selected:
    for row in rows:
        if row['attempt']!=selected['attempt']:continue
        html+='<tr>'+''.join(f'<td>{row[k]}</td>' for k in ('object','tray','physical_lifted','inside_matching_tray','xy_error_mm','passed'))+'</tr>'
html+='</table><p>完整影片以 overview 為主畫面，頭部及雙腕視角為小視窗。初始強調深度，其後於實際物件上疊加靜態觀測姿態與抓取候選；未宣稱連續姿態追蹤。nvblox 為已觀測靜態障礙物展示，未觀測網格採 +1 m。影片表示模擬時間。</p>'
(out/'review.html').write_text(html,encoding='utf-8')
print(json.dumps({'review':str(out),'selected_attempt':result['selected_attempt'],'status':selected['report']['status'] if selected else None},indent=2))
