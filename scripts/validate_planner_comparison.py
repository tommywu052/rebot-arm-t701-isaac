from pathlib import Path
import argparse
import hashlib
import json
import subprocess


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--require-all-passed',action='store_true')
    args=parser.parse_args()
    output=args.output.resolve()
    root=Path(__file__).resolve().parents[1]
    environment=json.loads((output/'environment.json').read_text())
    assert all(hashlib.sha256((root/name).read_bytes()).hexdigest()==digest for name,digest in environment['sha256'].items())
    comparison=json.loads((output/'comparison.json').read_text())
    successes,failures=[],[]
    checks=0
    for pipeline in ('ompl','cumotion'):
        summary=json.loads((output/pipeline/'summary.json').read_text())
        assert summary['seeds']==comparison['seeds']
        assert len(summary['trials'])==len(comparison['seeds'])
        for index,trial in enumerate(summary['trials'],1):
            folder=output/pipeline/f'trial-{index:02d}'
            events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
            assert trial['ik_backend']=='t701_sdk_wsl'
            assert trial['appearance_revision']=='white-lime-black-v6'
            expected_obstacles=summary.get('sampled_obstacles',[[]]*len(summary['trials']))[index-1]
            assert trial.get('obstacles',[])==expected_obstacles
            assert all(not a['metadata']['hardware_initialized'] for a in trial.get('sdk',{}).values())
            plans_file=folder/'moveit_plans.json'
            if plans_file.exists():
                for phase in json.loads(plans_file.read_text()):
                    actual=[o for o in phase['objects'] if o.get('kind')=='static_obstacle']
                    assert actual==expected_obstacles
            if trial['status']=='passed':
                expected_plugin={'ompl':'ompl_interface/OMPLPlanner','cumotion':'t701_cumotion_moveit/StandalonePlanner'}[pipeline]
                assert trial['moveit']['plugin']==expected_plugin and trial['moveit']['successful_plans']>0
                if pipeline=='cumotion':
                    assert trial['cumotion_native']['calls']==trial['moveit']['successful_plans']
                    assert trial['cumotion_native']['successful']==trial['cumotion_native']['calls']
                assert trial['skill_success'] and trial['action_status']==4
                assert all(a['lifted'] and a['placed'] for a in trial['arms'].values())
                assert trial['runtime_min_clearance_m']>=.002
                assert all(not a['metadata']['hardware_initialized'] for a in trial['sdk'].values())
                assert not any(e['event']=='collision_stop' for e in events)
                checks+=trial['runtime_collision_checks']
                successes.append({'pipeline':pipeline,'seed':trial['seed']})
            else:
                assert not trial['skill_success'] and trial['action_status']==6
                no_task_motion=not any(e['event']=='phase_complete' for e in events)
                failures.append({'pipeline':pipeline,'seed':trial['seed'],'error':trial['error'],
                                 'no_task_motion_executed':no_task_motion})
        movie=Path(summary['video'])
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(movie),'-f','null','-'],check=True)
    total=sum(p['total_pairs'] for p in comparison['planners'].values())
    assert len(successes)+len(failures)==total
    if args.require_all_passed:
        assert not failures and len(successes)==total
    expected_frames=sum(int(json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=nb_frames','-of','json',str(p)],text=True))['streams'][0]['nb_frames'])
        for p in sorted((output/'paired_clips').glob('pair-*.mp4')))
    assert int(comparison['video']['nb_frames'])==expected_frames and comparison['full_video_decode']=='passed'
    assert len(list((output/'paired_clips').glob('pair-*.mp4')))==len(comparison['seeds'])
    assert comparison['same_obstacle_spawns']
    outcome='; '.join(f"{name} {p['successful_pairs']}/{p['total_pairs']}" for name,p in comparison['planners'].items())
    result={'status':'passed','benchmark_result':outcome,
            'successful_trials':successes,'rejected_trials':failures,'runtime_collision_checks':checks,
            'frozen_runtime_sources_unchanged':True,'original_videos_full_decode':'passed',
            'comparison_video_full_decode':'passed','failed_trial_retained_and_labeled':bool(failures),
            'all_trials_passed':not failures,'common_safety_policy':comparison['common_policy']}
    (output/'validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
