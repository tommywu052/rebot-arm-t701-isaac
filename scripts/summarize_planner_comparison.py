"""Produce measured latency/success report and aligned review video."""
from pathlib import Path
import argparse
import csv
import html
import json
import statistics
import subprocess
import sys
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]


def mean(values):
    values=list(values)
    return statistics.mean(values) if values else None


def number(value, digits=3):
    return f'{value:.{digits}f}' if value is not None else '—'


def probe(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,nb_frames,duration,r_frame_rate','-of','json',str(path)],text=True))['streams'][0]


def failure_card(folder, pipeline, seed):
    canvas=Image.new('RGB',(1600,656),(20,25,34))
    for x,name in [(0,'overview_start.png'),(800,'head_start.png')]:
        source=folder/name
        if source.exists():
            canvas.paste(Image.open(source).convert('RGB').resize((800,600)),(x,56))
    draw=ImageDraw.Draw(canvas)
    draw.rectangle((0,0,1600,56),fill=(70,15,15))
    report=json.loads((folder/'report.json').read_text())
    draw.text((16,8),f'{pipeline.upper()} | seed {seed} | FAILED / SAFE STOP',fill='white',font_size=22)
    draw.text((16,34),str(report.get('error','See report'))[:155],fill=(255,190,180),font_size=15)
    draw.rectangle((0,625,1600,656),fill=(70,15,15))
    draw.text((16,632),'SAFE STOP | Failed outcome retained | No planner fallback | Actual initial camera frames',fill='white',font_size=18)
    path=folder/'failure_card.png'
    canvas.save(path)
    return path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--previous',type=Path)
    args=parser.parse_args()
    output=args.output.resolve()
    manifest=json.loads((output/'manifest.json').read_text())
    summaries={name:json.loads((output/name/'summary.json').read_text()) for name in ('ompl','cumotion')}
    assert summaries['ompl']['seeds']==summaries['cumotion']['seeds']==manifest['seeds']
    assert summaries['ompl']['sampled_positions']==summaries['cumotion']['sampled_positions']
    assert summaries['ompl'].get('sampled_obstacles')==summaries['cumotion'].get('sampled_obstacles')
    aggregates={}
    rows=[]
    for name,summary in summaries.items():
        calls=[]
        for i,trial in enumerate(summary['trials'],1):
            plan_path=output/name/f'trial-{i:02d}/moveit_plans.json'
            if plan_path.exists():
                phases=json.loads(plan_path.read_text())
                calls.extend(p for phase in phases for p in phase['plans'])
            row={'pipeline':name,'seed':trial['seed'],'status':trial['status'],
                 'placed_cubes':sum(a.get('placed',False) for a in trial.get('arms',{}).values()),
                 'moveit_queries':trial.get('moveit',{}).get('successful_plans'),
                 'moveit_reported_s':trial.get('moveit',{}).get('planning_time_s'),
                 'get_motion_plan_wall_s':trial.get('moveit',{}).get('service_wall_time_s'),
                 'gpu_backend_compute_s':trial.get('cumotion_native',{}).get('backend_compute_s'),
                 'skill_wall_s':trial.get('skill_wall_time_s'),
                 'minimum_guard_clearance_m':trial.get('runtime_min_clearance_m')}
            row['error']=trial.get('error','')
            rows.append(row)
        subset=[r for r in rows if r['pipeline']==name]
        durations=[r['get_motion_plan_wall_s'] for r in subset if r['status']=='passed' and r['get_motion_plan_wall_s'] is not None]
        aggregates[name]={'successful_pairs':summary['passed'],'total_pairs':summary['total'],
            'placed_cubes':sum(r['placed_cubes'] for r in subset),'total_cubes':2*summary['total'],
            'native_moveit_queries':len(calls),
            'timed_pairs':len(durations),
            'mean_service_wall_s_per_attempt':mean(r['get_motion_plan_wall_s'] for r in subset if r['get_motion_plan_wall_s'] is not None),
            'mean_reported_planning_s_per_pair':mean(r['moveit_reported_s'] for r in subset if r['status']=='passed' and r['moveit_reported_s'] is not None),
            'mean_service_wall_s_per_pair':mean(durations),
            'median_service_wall_ms_per_query':1000*statistics.median(p['service_wall_time_s'] for p in calls) if calls else None,
            'mean_service_wall_ms_per_query':1000*mean(p['service_wall_time_s'] for p in calls) if calls else None,
            'mean_skill_wall_s_per_attempt':statistics.mean(r['skill_wall_s'] for r in subset),
            'mean_skill_wall_s_per_successful_pair':mean(r['skill_wall_s'] for r in subset if r['status']=='passed'),
            'runtime_collision_checks':sum(t.get('runtime_collision_checks',0) for t in summary['trials']),
            'minimum_guard_clearance_m':min((r['minimum_guard_clearance_m'] for r in subset if r['minimum_guard_clearance_m'] is not None),default=None),
            'video':summary.get('video')}
    (output/'per_trial.csv').write_text('',encoding='utf-8')
    with (output/'per_trial.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    comparison={'status':manifest['status'],'seeds':manifest['seeds'],'same_cube_spawns':True,
        'timing_scope':'Complete GetMotionPlan wall time is the common primary metric. Adapter includes Windows/WSL RPC and full MoveIt mesh validation.',
        'warmup':'Core models constructed and warmed before trials; startup excluded from per-query times.',
        'obstacle_count':manifest.get('obstacle_count',0),'same_obstacle_spawns':True,
        'limitations':[f'{len(manifest["seeds"])} separated-workspace tabletop pairs; not a general planner benchmark.',
            'Obstacles are known static scene geometry; cube positions use head RGB-D perception.',
            'SDK Cartesian waypoints and the retained local joint corridor limit global detours; blocked waypoints count as failures.',
            'Same seeds fix cube spawns; camera rendering/iterative IK can vary slightly; query counts are reported.',
            'OMPL geometric RRTConnect and cuMotion trajectory optimization have different objectives; this measures task integration, not algorithmic equivalence.',
            'OMPL uses meshes, cuMotion optimizes with fitted spheres; common full MoveIt/SDK checks validate executed paths.',
            'Common phase timings are executed; native GPU time-optimal trajectory durations are not compared.'],
        'planners':aggregates,'trials':rows,'common_policy':manifest['common_policy']}
    common_seeds=sorted(set(r['seed'] for r in rows if r['pipeline']=='ompl' and r['status']=='passed') &
                        set(r['seed'] for r in rows if r['pipeline']=='cumotion' and r['status']=='passed'))
    comparison['matched_successful_seeds']={'seeds':common_seeds,
        'mean_service_wall_s_per_pair':{name:mean(r['get_motion_plan_wall_s'] for r in rows
            if r['pipeline']==name and r['seed'] in common_seeds) for name in aggregates}}
    if args.previous:
        previous=json.loads((args.previous/'comparison.json').read_text())
        prior=previous['planners']['cumotion']
        now=aggregates['cumotion']
        paired=[]
        for old in previous['trials']:
            if old['pipeline']!='cumotion' or old['status']!='passed':continue
            match=next((r for r in rows if r['pipeline']=='cumotion' and r['seed']==old['seed'] and r['status']=='passed'),None)
            if match:
                paired.append({'seed':old['seed'],'before_wall_s':old['get_motion_plan_wall_s'],
                               'after_wall_s':match['get_motion_plan_wall_s']})
        comparison['cuMotion_before_after']={'previous_report':str(args.previous.resolve()),
            'before_successful_pairs':prior['successful_pairs'],'after_successful_pairs':now['successful_pairs'],
            'before_mean_wall_s_per_completed_pair':prior['mean_service_wall_s_per_pair'],
            'after_mean_wall_s_per_completed_pair':now['mean_service_wall_s_per_pair'],
            'matched_successful_seeds':paired,
            'matched_seed_speedup':mean(p['before_wall_s'] for p in paired)/mean(p['after_wall_s'] for p in paired) if paired else None}
        preserved=['joint_corridor_slack_rad','sdk_planning_clearance_m','runtime_clearance_m','lookahead_s','task_phase_timing']
        assert all(previous['common_policy'][k]==manifest['common_policy'][k] for k in preserved)
        old_env=json.loads((args.previous/'environment.json').read_text())
        new_env=json.loads((output/'environment.json').read_text())
        protected=['ros2_ws/src/t701_moveit_config/config/planners.yaml',
                   'outputs/assets/cumotion/t701.urdf','outputs/assets/cumotion/t701_open.xrdf',
                   'outputs/assets/cumotion/t701_held.xrdf','t701_pick/dual_plan.py']
        assert all(old_env['sha256'][name]==new_env['sha256'][name] for name in protected)
        comparison['cuMotion_before_after'].update(unchanged_safety_fields=preserved,
            collision_models_and_safety_margins_unchanged=True,
            adapter_now_forwards_joint_corridors_to_native_cumotion=True)
    # Keep measured rates/times even if a failed run cannot produce aligned clips.
    (output/'comparison.json').write_text(json.dumps(comparison,indent=2))
    pair_dir=output/'paired_clips'
    pair_dir.mkdir(exist_ok=True)
    paired=[]
    for index,seed in enumerate(manifest['seeds'],1):
        folders={name:output/name/f'trial-{index:02d}' for name in ('ompl','cumotion')}
        clips={name:folders[name]/'t701_dual_pick_place.mp4' for name in folders}
        frames=max([609]+[int(probe(clip)['nb_frames']) for clip in clips.values() if clip.exists()])
        command=['ffmpeg','-hide_banner','-loglevel','error','-y']
        for name in ('ompl','cumotion'):
            trial=summaries[name]['trials'][index-1]
            if trial['status']!='passed':
                card=failure_card(folders[name],name,seed)
                command+=['-loop','1','-framerate','30','-i',str(card)]
            else:
                command+=['-i',str(clips[name])]
        pair=pair_dir/f'pair-{index:02d}.mp4'
        command+=['-filter_complex','[0:v][1:v]vstack=inputs=2[v]','-map','[v]','-an',
                  '-frames:v',str(frames),'-r','30','-c:v','libx264','-crf','20','-preset','fast',
                  '-pix_fmt','yuv420p','-movflags','+faststart',str(pair)]
        subprocess.run(command,check=True)
        paired.append(pair)
    movie=output/'ompl_vs_cumotion_dual_pick_place.mp4'
    playlist=output/'paired_clips.txt'
    playlist.write_text(''.join(f"file '{p.relative_to(output).as_posix()}'\n" for p in paired))
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0',
        '-i',str(playlist),'-c','copy','-movflags','+faststart',str(movie)],check=True)
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(movie),'-f','null','-'],check=True)
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-ss','8','-i',str(movie),'-frames:v','1',str(output/'comparison_preview.jpg')],check=True)
    comparison.update(comparison_video=str(movie),video=probe(movie),full_video_decode='passed')
    comparison['video_failure_policy']='Failed trial shown as labeled actual initial camera still; original failed clip retained.'
    (output/'comparison.json').write_text(json.dumps(comparison,indent=2))
    heading='<tr><th>Planner</th><th>Pairs</th><th>Cubes</th><th>MoveIt reported s/pair</th><th>GetMotionPlan wall s/pair</th><th>Median ms/query</th></tr>'
    table=''.join(f'<tr><td>{name}</td><td>{r["successful_pairs"]}/{r["total_pairs"]}</td><td>{r["placed_cubes"]}/{r["total_cubes"]}</td><td>{number(r["mean_reported_planning_s_per_pair"])}</td><td>{number(r["mean_service_wall_s_per_pair"])}</td><td>{number(r["median_service_wall_ms_per_query"],2)}</td></tr>' for name,r in aggregates.items())
    notes=''.join('<li>'+html.escape(note)+'</li>' for note in comparison['limitations'])
    history=''
    if 'cuMotion_before_after' in comparison:
        change=comparison['cuMotion_before_after']
        history=f'''<h2>cuMotion 修正與加速</h2><p>成功組數 {change['before_successful_pairs']}/3 → {change['after_successful_pairs']}/3。
平均規劃服務耗時 {change['before_mean_wall_s_per_completed_pair']:.2f} s → {change['after_mean_wall_s_per_completed_pair']:.2f} s。
兩次均成功的相同種子加速比：{change['matched_seed_speedup']:.2f}×。</p>
<p>短 IK 子段使用 32 次初始 L-BFGS、停用未被執行器採用的原生重計時；模型限制與幾何檢查保留。
關節狀態發布改為 100 Hz，降低兩個 planner 等待新狀態的延遲；模擬物理步進與 SDK 避碰頻率未變。</p>
<p>MoveIt 關節範圍已傳入原生服務；候選路徑超出時，以相同 cuMotion 建立受限模型並用 8 次迭代重試。
僅還原 float32 半個精度單位內的邊界捨入；完整 MoveIt 與 SDK 精確驗證仍保留，未改用其他 planner。</p>'''
    page=f'''<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>T701 OMPL / cuMotion comparison</title>
<style>body{{font:17px system-ui;max-width:1200px;margin:40px auto;background:#f4f6f4;color:#18231b}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:15px;border-bottom:1px solid #ddd;text-align:left}}video{{width:100%;max-height:85vh;background:#111}}li{{margin:10px 0}}</style>
<h1>T701 MoveIt 2：OMPL 與獨立版 cuMotion 1.1.0</h1><p>Isaac Sim 6.0.1 · 白綠 USD · WSL2 SDK · 雙臂避碰</p>
<p>Seeds: {manifest['seeds'][0]}–{manifest['seeds'][-1]} ({len(manifest['seeds'])} pairs per planner); obstacles per scene: {manifest.get('obstacle_count',0)}. Top: OMPL; bottom: cuMotion. Both include overview and head RGB-D camera. Video is aligned by physics simulation time; wall-clock planning pauses are measured in the table.</p>
<table>{heading}{table}</table><p>Primary latency: complete GetMotionPlan wall time; includes adapter transport and validation. Startup excluded. Planning-time means cover completed successful pairs only; failed planning records remain in the CSV/JSON. Failed video panels show clearly labeled actual initial camera stills.</p>
<p>All-attempt mean planning service time (partial failed attempts included): OMPL {number(aggregates['ompl']['mean_service_wall_s_per_attempt'])} s; cuMotion {number(aggregates['cumotion']['mean_service_wall_s_per_attempt'])} s.
Both planners succeeded on {len(common_seeds)} matching seeds. Their matched-seed mean service times are OMPL {number(comparison['matched_successful_seeds']['mean_service_wall_s_per_pair']['ompl'])} s and cuMotion {number(comparison['matched_successful_seeds']['mean_service_wall_s_per_pair']['cumotion'])} s.</p>
<video controls preload="metadata" src="{movie.name}" poster="comparison_preview.jpg"></video>{history}<h2>Scope</h2><ul>{notes}</ul>
<p><a href="comparison.json">JSON</a> · <a href="per_trial.csv">Per-trial CSV</a> · <a href="scene_manifest.json">Obstacle scenes</a> · <a href="environment.json">Frozen environment</a> · <a href="validation.json">Validation</a></p></html>'''
    (output/'comparison.html').write_text(page,encoding='utf-8')
    print(json.dumps(comparison,indent=2))


if __name__=='__main__':
    main()
