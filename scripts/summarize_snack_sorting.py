"""Write every sorting attempt to UTF-8 CSV and a measured JSON summary."""
from pathlib import Path
import argparse
import csv
import json
import subprocess
import re
import numpy as np
from scipy.spatial.transform import Rotation

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, default=Path('outputs/snack-sorting'))
a = p.parse_args()
a.root.mkdir(parents=True, exist_ok=True)
rows = []
attempts = []
for path in sorted(a.root.glob('trial-*/sorting_report.json')):
    report = json.loads(path.read_text())
    attempts.append({'trial': path.parent.name, **report})
    pose_metrics = {}
    truth_path = path.parent/'evaluation_ground_truth.json'
    if truth_path.exists():
        truth = json.loads(truth_path.read_text())
        for name, item in report.get('objects', {}).items():
            measured = np.asarray(item['world_from_object'])
            actual = truth[item['arm']]
            q = actual['quaternion_wxyz']
            rotation = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
            # A textureless cuboid is invariant to 180-degree rotations about axes.
            symmetry = [np.diag(s) for s in ((1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1))]
            angle = min(Rotation.from_matrix(rotation.T @ measured[:3,:3] @ s).magnitude() for s in symmetry)
            pose_metrics[name] = (float(np.linalg.norm(measured[:3,3]-actual['position'])), float(np.rad2deg(angle)))
    models = {}
    for stage, filename in [('stereo', 'stereo/report.json'), ('pose', 'pose/report.json')]:
        candidate = path.parent/filename
        models[stage] = json.loads(candidate.read_text()) if candidate.exists() else {}
    grasps = path.parent/'graspgenx/grasps.json'
    native_plans = path.parent/'direct_plans.json'
    native_calls = report.get('planning', {}).get('native_calls', 0)
    native_backend_s = native_wall_s = None
    if native_plans.exists():
        plans = json.loads(native_plans.read_text())
        native_calls = sum(len(entry['plans']) for entry in plans)
        native_backend_s = sum(call['planning_time_s'] for entry in plans for call in entry['plans'])
        native_wall_s = sum(entry.get('request_wall_time_s',0.) for entry in plans)
    graspgenx_s = json.loads(grasps.read_text()).get('elapsed_s') if grasps.exists() else None
    video = path.parent/'t701_snack_sorting.mp4'
    duration = None
    app_wall_s = None
    for log in (a.root/(path.parent.name+'.log'), a.root.parent/('snack-sorting-'+path.parent.name+'.log')):
        if log.exists():
            matches = re.findall(r'\[([0-9.]+)s\] Simulation App Shutting Down', log.read_text(errors='replace'))
            if matches:
                app_wall_s = float(matches[-1])
                break
    if video.exists():
        probe = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', str(video)], capture_output=True, text=True)
        if probe.returncode == 0:
            duration = float(json.loads(probe.stdout)['format']['duration'])
    for name in ('oreo', 'chips'):
        item = report.get('objects', {}).get(name, {})
        position_error, angle_error = pose_metrics.get(name, (None, None))
        depth_mae = depth_p95 = depth_bias = None
        capture = path.parent/'capture'
        if (capture/'observation.npz').exists() and (capture/'selected_depth.npy').exists() and (capture/(name+'_mask.png')).exists():
            from PIL import Image
            original = np.load(capture/'observation.npz')['depth_m']
            selected = np.load(capture/'selected_depth.npy')
            mask = np.asarray(Image.open(capture/(name+'_mask.png'))) > 0
            valid = mask & np.isfinite(original) & np.isfinite(selected) & (original > 0) & (selected > 0)
            difference = selected[valid]-original[valid]
            if len(difference):
                depth_mae = float(np.mean(np.abs(difference)))
                depth_p95 = float(np.quantile(np.abs(difference), .95))
                depth_bias = float(np.median(difference))
        rows.append({'trial': path.parent.name, 'object': name, 'status': report['status'],
            'depth_source': report['depth_source'], 'stereo_status': models['stereo'].get('status', 'not_run'),
            'stereo_s': models['stereo'].get('elapsed_s'), 'pose_status': models['pose'].get('status', 'not_run'),
            'stereo_valid_depth_fraction': models['stereo'].get('valid_depth_fraction'),
            'depth_mae_m': depth_mae, 'depth_p95_m': depth_p95, 'depth_median_bias_m': depth_bias,
            'pose_s': models['pose'].get('elapsed_s'), 'graspgenx_completed': grasps.exists(),
            'graspgenx_s': graspgenx_s,
            'selected_grasp_source': item.get('grasp_selection', {}).get('source'),
            'selected_grasp_confidence': item.get('grasp_selection', {}).get('confidence'),
            'ik_seed_strategy': item.get('grasp_selection', {}).get('ik_seed_strategy'),
            'projected_grasp_width_m': item.get('grasp_selection', {}).get('projected_width_m'),
            'wrist_pregrasp_points': report.get('wrist_pregrasp_observations', {}).get(item.get('arm'), {}).get('points_on_expected_object'),
            'native_cumotion_calls': native_calls,
            'cumotion_backend_compute_s': native_backend_s, 'cumotion_phase_wall_s': native_wall_s,
            'runtime_mesh_checks': report.get('runtime_mesh_checks'),
            'pose_translation_error_m': position_error, 'pose_symmetric_rotation_error_deg': angle_error,
            'arm': item.get('arm'), 'target_plate': item.get('target_plate'),
            'classification_correct': (item['arm'] == {'oreo': 'left', 'chips': 'right'}[name]) if item.get('arm') else None,
            'lifted': item.get('lifted', False), 'placed': item.get('placed', False),
            'inside_plate': item.get('inside_plate'),
            'placement_error_m': item.get('placement_error_m'), 'video_duration_s': duration,
            'isaac_app_wall_s': app_wall_s,
            'video': str(video) if video.exists() else '', 'failure': report.get('error', '')})
with (a.root/'validation.csv').open('w', newline='', encoding='utf-8-sig') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['trial', 'status'])
    writer.writeheader()
    writer.writerows(rows)
completed = sum(t['status'] == 'passed' for t in attempts)
summary = {'attempts': len(attempts), 'passed': completed,
    'e2e_success_rate': completed/len(attempts) if attempts else None,
    'objects_lifted': sum(r['lifted'] for r in rows), 'objects_placed': sum(r['placed'] for r in rows),
    'attempt_records': attempts, 'validation_rows': rows,
    'scope': 'Isaac Sim only; nominal ideal D435i + D405 camera models; all attempts including setup failures retained'}
protocol = a.root/'validation_protocol.json'
if protocol.exists():
    cases = json.loads(protocol.read_text())['cases']
    names = {case['trial'] for case in cases}
    selected = [trial for trial in attempts if trial['trial'] in names]
    selected_rows = [row for row in rows if row['trial'] in names]
    fingerprints = {json.dumps(trial.get('pipeline_source_sha256', {}), sort_keys=True) for trial in selected}
    passed = sum(trial['status'] == 'passed' for trial in selected)
    summary['validation_batch'] = {'declared_cases': len(cases), 'reported_cases': len(selected),
        'finished_cases': sum(trial['status'] in ('passed', 'failed', 'aborted') for trial in selected),
        'passed': passed, 'e2e_success_rate': passed/len(cases),
        'same_pipeline_source': len(fingerprints) == 1, 'rows': selected_rows}
    with (a.root/'validation_cases.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['trial', 'status'])
        writer.writeheader()
        writer.writerows(selected_rows)
(a.root/'validation.json').write_text(json.dumps(summary, indent=2))
display = {key: value for key, value in summary.items() if key not in ('attempt_records', 'validation_rows', 'validation_batch')}
if 'validation_batch' in summary:
    display['validation_batch'] = {key: value for key, value in summary['validation_batch'].items() if key != 'rows'}
print(json.dumps(display, indent=2))
