"""Invoke the ROS 2 skill through its gateway and retain all trial outcomes."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.moveit_client import MoveItClient
from t701_pick.dual_plan import placements
from t701_pick.obstacles import tabletop_obstacles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--seed', type=int, default=20261208)
    parser.add_argument('--obstacle-count',type=int,default=0)
    parser.add_argument('--backend',choices=('moveit','direct'),default='moveit')
    parser.add_argument('--pipeline', choices=('ompl', 'cumotion'), default='ompl')
    parser.add_argument('--output', default='outputs/dual-moveit-ompl-601')
    args = parser.parse_args()
    if not 1 <= args.trials <= 100:
        raise ValueError('Use 1 to 100 trials')
    output = (ROOT / args.output).resolve()
    output.relative_to(ROOT / 'outputs')
    if (output / 'summary.json').exists():
        raise FileExistsError('Choose a fresh output directory')
    output.mkdir(parents=True, exist_ok=True)
    summary = {'status': 'running', 'backend':args.backend,'skill': '/t701/dual_pick_place' if args.backend=='moveit' else 'Python dual pick-place', 'pipeline': args.pipeline,
               'seeds': [args.seed + i for i in range(args.trials)], 'trials': [],
               'sampled_positions': [placements(args.seed+i) for i in range(args.trials)],
               'obstacle_count':args.obstacle_count,
               'sampled_obstacles':[tabletop_obstacles(args.seed+i,args.obstacle_count) for i in range(args.trials)]}
    clips = []
    for index, seed in enumerate(summary['seeds'], 1):
        folder = output / f'trial-{index:02d}'
        print(f'Calling ROS 2 DualPickPlace {index}/{args.trials}, seed={seed}', flush=True)
        client = MoveItClient(timeout=720, pipeline=args.pipeline) if args.backend=='moveit' else None
        native_log = ROOT / 'outputs/cumotion-service/plans.jsonl' if args.backend=='moveit' else folder/'cumotion_native_calls.jsonl'
        previous_lines = len(native_log.read_text().splitlines()) if args.pipeline == 'cumotion' and native_log.exists() else 0
        try:
            began = time.perf_counter()
            if client is not None:
                result = client.request('skill', seed=seed, pipeline=args.pipeline, obstacle_count=args.obstacle_count,output=folder.relative_to(ROOT).as_posix())
            else:
                process=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass',
                    '-File',str(ROOT/'scripts/invoke_direct_trial.ps1'),'-Seed',str(seed),
                    '-OutputDirectory',folder.relative_to(ROOT).as_posix(),'-ObstacleCount',str(args.obstacle_count)],timeout=700)
                report=json.loads((folder/'report.json').read_text())
                success=process.returncode==0 and report.get('status')=='passed'
                result={'report':report,'success':success,'status':None}
                (folder/'skill_result.json').write_text(json.dumps({'action':None,'backend':'direct','success':success,
                    'canceled':False,'simulator_returncode':process.returncode,'report':report},indent=2))
            skill_seconds = time.perf_counter() - began
        finally:
            if client is not None:
                client.close()
        trial = result['report']
        if args.pipeline == 'cumotion' and native_log.exists():
            native = [json.loads(line) for line in native_log.read_text().splitlines()[previous_lines:]]
            (folder / 'cumotion_native_calls.json').write_text(json.dumps(native, indent=2))
            trial['cumotion_native'] = {'calls': len(native), 'successful': sum(p['success'] for p in native),
                'backend_compute_s': sum(p['backend_compute_s'] for p in native), 'version': '1.1.0',
                'bounded_replans':sum(p.get('bounded_replan',False) for p in native),
                'distribution': 'Windows CUDA 13.0 standalone Python wheel', 'warmup_excluded': True}
        trial.update(trial=index, seed=seed, status=trial.get('status','failed'), action_status=result['status'],
                     skill_success=result['success'], skill_wall_time_s=skill_seconds)
        summary['trials'].append(trial)
        (output / 'summary.json').write_text(json.dumps(summary, indent=2))
        clip = folder / 't701_dual_pick_place.mp4'
        if clip.exists() and clip.stat().st_size > 1024:
            clips.append(clip)
        print(f'Pair {index}: {trial.get("status", "failed")}; ROS action status={result["status"]}', flush=True)
    summary.update(passed=sum(t.get('status') == 'passed' and t['skill_success'] for t in summary['trials']), total=args.trials)
    summary['status'] = 'passed' if summary['passed'] == args.trials else 'failed'
    if clips:
        playlist = output / 'clips.txt'
        playlist.write_text(''.join(f"file '{clip.relative_to(output).as_posix()}'\n" for clip in clips))
        movie = output / f't701_{args.backend}_{args.pipeline}_dual_pick_place.mp4'
        subprocess.run([shutil.which('ffmpeg'), '-y', '-hide_banner', '-loglevel', 'error', '-f', 'concat',
                        '-safe', '0', '-i', str(playlist), '-c', 'copy', '-movflags', '+faststart', str(movie)], check=True)
        summary.update(video=str(movie), recorded_trials=len(clips))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ('status', 'passed', 'total', 'video') if k in summary}), flush=True)
    return 0 if summary['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
