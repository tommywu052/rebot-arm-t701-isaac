from pathlib import Path
import csv,json,statistics,subprocess,sys,html
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from summarize_planner_comparison import probe,failure_card


def average(values):
    values=list(values)
    return statistics.mean(values) if values else None


def main():
    output=ROOT/'outputs/moveit-vs-direct-cumotion-5-601'
    manifest=json.loads((output/'manifest.json').read_text())
    summaries={name:json.loads((output/name/'summary.json').read_text()) for name in ('moveit','direct')}
    assert summaries['moveit']['seeds']==summaries['direct']['seeds']==manifest['seeds']
    assert summaries['moveit']['sampled_positions']==summaries['direct']['sampled_positions']
    assert summaries['moveit']['sampled_obstacles']==summaries['direct']['sampled_obstacles']
    rows=[];aggregates={}
    for name,summary in summaries.items():
        for trial in summary['trials']:
            planning=trial.get('moveit' if name=='moveit' else 'direct',{})
            rows.append({'backend':name,'seed':trial['seed'],'status':trial['status'],
                'placed_cubes':sum(a.get('placed',False) for a in trial.get('arms',{}).values()),
                'phase_planning_wall_s':planning.get('phase_request_wall_time_s'),
                'native_compute_s':trial.get('cumotion_native',{}).get('backend_compute_s'),
                'interval_calls':planning.get('attempted_plans'),
                'mesh_samples':planning.get('mesh_samples'),
                'skill_wall_s':trial['skill_wall_time_s'],'runtime_min_clearance_m':trial.get('runtime_min_clearance_m'),
                'error':trial.get('error','')})
        selected=[r for r in rows if r['backend']==name]
        completed=[r for r in selected if r['status']=='passed']
        aggregates[name]={'successful_pairs':summary['passed'],'total_pairs':summary['total'],
            'placed_cubes':sum(r['placed_cubes'] for r in selected),'total_cubes':2*summary['total'],
            'mean_phase_planning_wall_s_per_completed_pair':average(r['phase_planning_wall_s'] for r in completed),
            'mean_native_compute_s_per_completed_pair':average(r['native_compute_s'] for r in completed),
            'mean_full_skill_wall_s_per_completed_pair':average(r['skill_wall_s'] for r in completed),
            'mean_phase_planning_wall_s_all_attempts':average(r['phase_planning_wall_s'] for r in selected if r['phase_planning_wall_s'] is not None),
            'interval_calls':sum(r['interval_calls'] or 0 for r in selected),
            'runtime_checks':sum(t.get('runtime_collision_checks',0) for t in summary['trials']),
            'minimum_runtime_clearance_m':min((r['runtime_min_clearance_m'] for r in selected if r['runtime_min_clearance_m'] is not None),default=None)}
    common=set(r['seed'] for r in rows if r['backend']=='moveit' and r['status']=='passed') & set(r['seed'] for r in rows if r['backend']=='direct' and r['status']=='passed')
    matched={name:average(r['phase_planning_wall_s'] for r in rows if r['backend']==name and r['seed'] in common) for name in summaries}
    result={'status':manifest['status'],'seeds':manifest['seeds'],'same_cube_and_obstacle_spawns':True,
        'native_version':'1.1.0','planners':aggregates,'trials':rows,
        'matched_successful_seeds':sorted(common),'matched_phase_wall_s':matched,
        'matched_planning_speedup':matched['moveit']/matched['direct'] if matched['direct'] else None,
        'primary_timing':manifest['primary_timing'],
        'limitations':['Five separated-workspace scenes, known static boxes with reserved grasp/drop access.',
            'Same seeds fix scene geometry; GPU rendering and iterative SDK IK can produce small waypoint differences between runs.',
            'Same native DLL/Python extension, robot assets, optimizer configuration, SDK IK, convex guard and phase durations.',
            'MoveIt uses FCL full-mesh validation; direct uses ROS-free Coal triangle meshes, validates endpoints and densified paths in phase batches.',
            'Measured speed difference includes validation implementation and batching as well as transport/state synchronization; it is not ROS 2 overhead in isolation.',
            'Direct library model initialization/warmup is excluded from planning calls and included in the full skill wall time.',
            'WSL SDK FK/IK, full-mesh validation and independent convex safety checks still use local TCP in the direct backend.']}
    (output/'comparison.json').write_text(json.dumps(result,indent=2))
    with (output/'per_trial.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    clips=output/'paired_clips';clips.mkdir(exist_ok=True)
    for index,seed in enumerate(manifest['seeds'],1):
        command=['ffmpeg','-hide_banner','-loglevel','error','-y'];lengths=[609]
        for name in ('moveit','direct'):
            folder=output/name/f'trial-{index:02d}'
            trial=summaries[name]['trials'][index-1]
            if trial['status']=='passed':
                movie=folder/'t701_dual_pick_place.mp4';lengths.append(int(probe(movie)['nb_frames']))
                command+=['-i',str(movie)]
            else:
                command+=['-loop','1','-framerate','30','-i',str(failure_card(folder,name,seed))]
        command+=['-filter_complex','[0:v][1:v]vstack=inputs=2[v]','-map','[v]','-an','-frames:v',str(max(lengths)),
                  '-r','30','-c:v','libx264','-crf','20','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(clips/f'pair-{index:02d}.mp4')]
        subprocess.run(command,check=True)
    playlist=output/'pairs.txt'
    playlist.write_text(''.join(f"file 'paired_clips/pair-{i:02d}.mp4'\n" for i in range(1,len(manifest['seeds'])+1)))
    movie=output/'moveit_vs_direct_cumotion.mp4'
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(playlist),'-c','copy','-movflags','+faststart',str(movie)],check=True)
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(movie),'-f','null','-'],check=True)
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-ss','8','-i',str(movie),'-frames:v','1',str(output/'comparison_preview.jpg')],check=True)
    result.update(video=probe(movie),comparison_video=str(movie),full_video_decode='passed')
    (output/'comparison.json').write_text(json.dumps(result,indent=2))
    fmt=lambda value:'—' if value is None else f'{value:.3f}'
    table=''.join(f'<tr><td>{name}</td><td>{p["successful_pairs"]}/{p["total_pairs"]}</td><td>{p["placed_cubes"]}/{p["total_cubes"]}</td><td>{fmt(p["mean_phase_planning_wall_s_per_completed_pair"])}</td><td>{fmt(p["mean_native_compute_s_per_completed_pair"])}</td><td>{fmt(p["mean_full_skill_wall_s_per_completed_pair"])}</td></tr>' for name,p in aggregates.items())
    notes=''.join('<li>'+html.escape(n)+'</li>' for n in result['limitations'])
    page=f'''<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>T701 MoveIt / direct cuMotion</title>
<style>body{{font:17px system-ui;max-width:1200px;margin:40px auto;background:#f4f6f4;color:#18231b}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:14px;border-bottom:1px solid #ddd;text-align:left}}video{{width:100%;max-height:85vh;background:#111}}</style>
<h1>T701：MoveIt cuMotion 與 Isaac Sim 程序內 cuMotion</h1><p>Seeds 20261208–20261212 · 三個相同隨機箱體 · 白綠 USD · WSL2 SDK · 相同 cuMotion 1.1.0</p>
<table><tr><th>Backend</th><th>Pairs</th><th>Placements</th><th>Complete phase planning s/pair</th><th>Native compute s/pair</th><th>Full skill wall s/pair</th></tr>{table}</table>
<p>完整規劃計時包含場景／附著更新、傳輸、求解及網格驗證。模型初始化與 SDK 路點 IK 不計入此欄，完整任務時間則包含啟動與物理執行。所有失敗均保留，未更換種子。</p>
<p>兩者均成功的種子數：{len(common)}。Matched planning speedup: {fmt(result['matched_planning_speedup'])}×.</p>
<video controls preload="metadata" src="{movie.name}" poster="comparison_preview.jpg"></video><p>上：MoveIt + cuMotion TCP 服務；下：Isaac Sim 程序內 cuMotion。全景與頭部相機，按模擬時間對齊；規劃等待耗時見表格。</p>
<h2>架構差異</h2><table><tr><th></th><th>MoveIt</th><th>Direct</th></tr>
<tr><td>入口</td><td>ROS Action / GetMotionPlan</td><td>Python method</td></tr>
<tr><td>cuMotion</td><td>WSL 外掛 → TCP → Windows library</td><td>Isaac Sim 同程序 library</td></tr>
<tr><td>場景與附著</td><td>PlanningScene / AttachedCollisionObject</td><td>明確 world / attached 狀態與 wrist-relative payload</td></tr>
<tr><td>完整網格驗證</td><td>MoveIt FCL</td><td>WSL Coal BVH，無 ROS</td></tr>
<tr><td>獨立安全檢查</td><td colspan="2">相同 SDK 凸包預檢、雙臂避碰、2 mm runtime guard 與 100 ms lookahead</td></tr></table>
<p>省略 ROS 不保證整體任務加速：此輪也改變驗證實作與批次方式，不能將全部差距歸因於 ROS 2。SDK 與驗證仍有跨 WSL 的呼叫。</p>
<ul>{notes}</ul><p><a href="per_trial.csv">CSV</a> · <a href="comparison.json">JSON</a> · <a href="scene_manifest.json">Scenes</a> · <a href="manifest.json">Frozen sources</a> · <a href="validation.json">Validation</a></p></html>'''
    (output/'comparison.html').write_text(page,encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
