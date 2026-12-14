"""Validate all reported outcomes, native planner evidence and the full movie."""
from pathlib import Path
import argparse
import json
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    summary = json.loads((output / 'summary.json').read_text())
    trials = summary['trials']
    pipeline = summary['pipeline']
    plugin = {'ompl': 'ompl_interface/OMPLPlanner', 'cumotion': 't701_cumotion_moveit/StandalonePlanner'}[pipeline]
    assert summary['status'] == 'passed' and summary['total'] == len(trials)
    assert summary['passed'] == len(trials) and summary['recorded_trials'] == len(trials)
    assert all(t['skill_success'] and t['action_status'] == 4 for t in trials)
    assert all(t['appearance_revision'] == 'white-lime-black-v6' for t in trials)
    assert all(t['ik_backend'] == 't701_sdk_wsl' for t in trials)
    assert all(a['lifted'] and a['placed'] for t in trials for a in t['arms'].values())
    assert all(t['runtime_min_clearance_m'] >= t['collision_policy']['runtime_margin_m'] for t in trials)
    assert all(t['moveit']['pipeline'] == pipeline and t['moveit']['group'] == 'both_arms' and
               t['moveit']['plugin'] == plugin and t['moveit']['successful_plans'] > 0 for t in trials)
    plans = []
    for i, trial in enumerate(trials, 1):
        phase_plans = json.loads((output / f'trial-{i:02d}/moveit_plans.json').read_text())
        assert all(phase['plugin'] == plugin for phase in phase_plans)
        native = [p for phase in phase_plans for p in phase['plans']]
        assert len(native) == trial['moveit']['successful_plans']
        assert all(p['error_code'] == 1 for p in native)
        plans.extend(native)
        skill = json.loads((output / f'trial-{i:02d}/skill_result.json').read_text())
        assert skill['success'] and not skill['canceled'] and skill['simulator_returncode'] == 0
        assert all(not a['metadata']['hardware_initialized'] for a in trial['sdk'].values())
    video = Path(summary['video'])
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,nb_frames,r_frame_rate,duration', '-of', 'json', str(video)], text=True))['streams'][0]
    assert int(probe['nb_frames']) == sum(t['video_frames'] for t in trials)
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', str(video), '-f', 'null', '-'], check=True)
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-ss', '8', '-i', str(video),
                    '-frames:v', '1', str(output / 'video_preview.jpg')], check=True)
    result = {'status': 'passed', 'skill': '/t701/dual_pick_place', 'successful_pairs': len(trials),
        'successful_cube_placements': len(trials)*2, 'ros_action_statuses': [t['action_status'] for t in trials],
        'appearance_revision': trials[0]['appearance_revision'], 'pipeline': pipeline,
        'planner_plugin': plugin, 'planning_group': 'both_arms',
        'native_moveit_successful_plans': len(plans),
        'native_planning_time_s': sum(p['planning_time_s'] for p in plans),
        'sdk_ik_requests': sum(a['rpc']['ik_requests'] for t in trials for a in t['sdk'].values()),
        'runtime_collision_checks': sum(t['runtime_collision_checks'] for t in trials),
        'minimum_clearance_m': min(t['runtime_min_clearance_m'] for t in trials),
        'minimum_inter_arm_distance_m': min(t['runtime_min_inter_arm_distance_m'] for t in trials),
        'mean_localization_error_m': sum(d['error_m'] for t in trials for d in t['detections'].values()) / (2*len(trials)),
        'video': probe, 'full_video_decode': 'passed', 'hardware_initialized': False,
        'cumotion_enabled': trials[0]['planner']['cumotion_enabled']}
    (output / 'validation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
