"""Compare two completed T701 sorting simulations without sending commands.

Match plans to actual 60 Hz joint targets, not the position of a candidate in
the planner log. The original trial did not record per-phase path hashes.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.kinematics import Arm

PHASES = ('pick_approach', 'sort_transfer')
ARMS = ('left', 'right')


def load(file):
    return json.loads(file.read_text(encoding='utf-8-sig'))


def write_csv(file, rows):
    with file.open('w', newline='', encoding='utf-8-sig') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tcp(arm, q):
    """Vectorized URDF forward kinematics. Return positions in mm."""
    transform = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    for angle, origin, axis in zip(q.T, arm.origins, arm.axes):
        transform = transform @ origin
        transform[:, :3, :3] = transform[:, :3, :3] @ Rotation.from_rotvec(angle[:, None] * axis).as_matrix()
    return 1000 * (transform[:, :3, 3] + transform[:, :3, :3] @ arm.tcp_offset)


def length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def split_by_time(trace):
    return np.split(trace, np.flatnonzero(np.diff(trace[:, 0]) > 0.28) + 1)


def path_digest(q):
    return hashlib.sha256(np.asarray(q, dtype='<f8').tobytes()).hexdigest()


def select_plan(candidates, block, schedule, expected_hash=None):
    # Reconstruct the command sequence, including the exact open_at_goal hold.
    alpha = (block[:, 0] - block[0, 0]) / schedule['seconds']
    if schedule['schedule'] == 'open_at_goal':
        alpha = alpha / .8
    alpha = np.clip(alpha, 0, 1)
    for entry in reversed(candidates):
        q = np.asarray(entry['path'])
        if expected_hash and path_digest(q) != expected_hash:
            continue
        t = alpha * (len(q) - 1)
        ref = np.column_stack([np.interp(t, np.arange(len(q)), axis) for axis in q.T])
        if np.allclose(ref, block[:, 1:], atol=1e-6, rtol=0):
            return entry
    raise ValueError('No successful planner path matches executed commands for ' + schedule['phase'])


def measure(folder, optimized=False):
    r = load(folder / 'sorting_report.json')
    evaluation = r['unknown_obstacle_evaluation']
    if not (r['status'] == 'passed' and r['placed_count'] == 10 and
            r['whole_task_preflight_passed'] and r['whole_task_preflight_observations_restored']
            and evaluation['passed'] and all(d['left_on_table'] for d in r['distractor_evaluation'].values())):
        raise ValueError(f'Incomplete run at {folder}')
    observation = load(folder / 'evaluation_actual_trace.json')
    recorded = r.get('executed_segments', [])
    order = r['execution_order']
    arms = {side: Arm(ROOT / 'outputs/assets/T701_sim.urdf', side[0]) for side in ARMS}
    plans = {p: [] for p in PHASES}
    for entry in load(folder / 'direct_plans.json'):
        if entry.get('success') and entry['phase'] in plans:
            plans[entry['phase']].append(entry)
    with np.load(folder / 'joint_targets.npz') as targets:
        names = targets['dof_names'].tolist()
        columns = [1 + names.index(j) for side in ARMS for j in arms[side].names]
        blocks = split_by_time(targets['trace'][:, [0] + columns])
    if len(blocks) != 100 or (optimized and len(recorded) != len(blocks)):
        raise ValueError('Incomplete phase timing metadata')
    pose = load(folder / 'perception_validation.json')
    metadata = r['planner_metadata']
    results = []
    for i, name in enumerate(order):
        obj = r['objects'][name]
        side = obj['arm']
        arm = arms[side]
        index = ARMS.index(side)
        moving = slice(index * 7, index * 7 + 7)
        fixed = slice(7, 14) if side == 'left' else slice(0, 7)
        schedule = r['whole_task_plan'][name]['phase_schedule']
        for j, phase in enumerate(schedule):
            p = phase['phase']
            if p not in PHASES:
                continue
            k = i * 10 + j
            block = blocks[k]
            command = block[:, 1:][:, moving]
            digest = None
            if recorded:
                actual = recorded[k]
                if (actual['object'], actual['phase']) != (name, p) or actual['command_index'] != sum(map(len, blocks[:k])):
                    raise ValueError('Phase boundaries disagree with executed segment metadata')
                digest = actual['path_sha256']
                phase = {**phase, 'seconds': actual['seconds']}
            entry = select_plan(plans[p], block, phase, digest)
            q = np.asarray(entry['path'])
            active = q[:, moving]
            native = entry['plans'][0]['native']
            if native['nvblox_esdf_sha256'] != r['nvblox']['esdf_sha256']:
                raise ValueError('Native solver did not use the reported ESDF')
            margin = native.get('joint_margin_rad')
            still = float(np.abs(q[:, fixed] - q[0, fixed]).max())
            lo, hi = np.minimum(active[0], active[-1]), np.maximum(active[0], active[-1])
            overshoot = float(max(0, (lo - active).max(), (active - hi).max()))
            if optimized:
                if not (native.get('bounded_first') and margin == .18 and native['num_seeds'] == 4
                        and native['initial_iterations'] == 32 and native['native_attempts'] == 1
                        and overshoot <= .1800001 and still <= .0001001
                        and (active >= arm.lower - 1e-7).all() and (active <= arm.upper + 1e-7).all()):
                    raise ValueError(f'Sorting bounds or solver settings differ for {name} {p}')
            samples = [t for t in observation if t['object'] == name and
                       block[0, 0] - 1e-5 <= t['time_s'] <= block[-1, 0] + 1e-5]
            times = np.array([s['time_s'] for s in samples])
            match = np.argmin(abs(block[:, 0, None] - times), axis=0)
            if len(times) < 2 or np.max(abs(times - block[match, 0])) > 1e-6:
                raise ValueError('Feedback and command timing mismatch')
            planned = tcp(arm, active)
            commanded = tcp(arm, command)
            measured = tcp(arm, np.array([s['state'][side] for s in samples]))
            err = np.linalg.norm(measured - commanded[match], axis=1)
            vel = abs(np.diff(command, axis=0) / np.diff(block[:, 0])[:, None])
            # 120 unrecorded updates, then the first rendered frame at 2.05 s.
            video_start = float(block[0, 0] - 2.05)
            params = native['retry_parameters'] or metadata['optimizer_configuration']['parameters']
            results.append(dict(
                object=name, arm=side, phase=p, video_s=video_start,
                seconds=phase['seconds'], length_mm=length(planned), commanded_mm=length(commanded),
                endpoint_mm=float(np.linalg.norm(planned[-1] - planned[0])),
                peak_z_mm=float(measured[:, 2].max()), max_tracking_delta_mm=float(err.max()),
                peak_target_speed_rad_s=float(vel.max()), fixed_arm_excursion_rad=still,
                moving_arm_excursion_rad=overshoot, margin_rad=margin,
                seeds=native.get('num_seeds', params['trajopt/num_seeds']),
                iterations=native.get('initial_iterations', params['trajopt/lbfgs/initial_iterations']),
                native_solve_s=native['backend_compute_s'], native_trajectory_s=native['duration_s'],
                bounded_first=native.get('bounded_first', False), path_sha256=path_digest(q),
                joint_start=active[0].tolist(), joint_goal=active[-1].tolist(),
                joint_min=active.min(axis=0).tolist(), joint_max=active.max(axis=0).tolist(),
                times_s=(times - block[0, 0]).tolist(), measured_xyz_mm=measured.tolist()))
    if len(results) != 20 or any(sum(x['arm'] == s for x in results) != 10 for s in ARMS):
        raise ValueError('Expected five approaches and five transfers per arm')
    obj_results = r['objects']
    errors = [v['evaluation']['xy_error_mm'] for v in obj_results.values()]
    summary = dict(
        lifted=sum(x['physical_lifted'] for x in obj_results.values()), placed=r['placed_count'],
        xy_mean_mm=float(np.mean(errors)), xy_max_mm=max(errors),
        static_obstacle_samples=evaluation['pose_trace_samples'],
        static_obstacle_checks_passed=evaluation['passed'],
        red_displacement_mm=r['distractor_evaluation']['red_01']['displacement_mm'],
        blue_displacement_mm=r['distractor_evaluation']['blue_01']['displacement_mm'],
        native_calls=r['planning']['native_calls'],
        phase_seconds=sum(x['seconds'] for x in results),
        max_sampled_tracking_delta_mm=max(x['max_tracking_delta_mm'] for x in results),
        peak_target_speed_rad_s=max(x['peak_target_speed_rad_s'] for x in results),
        initial_pose_mean_mm=pose['mean_translation_error_mm'],
        symmetry_aware_deg=pose['mean_orientation_error_symmetry_aware_deg'],
        stereo_valid_fraction=r['stereo']['valid_depth_fraction'],
        mapped_obstacles=len(r['nvblox']['mapped_obstacles']),
        voxel_mm=1000*r['nvblox']['voxel_size_m'],
        initial_stereo_s=load(folder/'stereo/report.json')['elapsed_s'],
        initial_pose_s=load(folder/'pose/report.json')['elapsed_s'],
        grasps_s=load(folder/'graspgenx/grasps.json')['elapsed_s'],
        mapping_s=r['nvblox']['elapsed_s'],
        camera_video_seconds=load(folder/'overview_review_transform.json')['output_frames']/15,
    )
    return r, results, summary


def common_measurements(first, second):
    """Use only measured states at matching relative offsets. No interpolation."""
    t1 = np.array(first['times_s'])
    t2 = np.array(second['times_s'])
    i, j = np.where(abs(t1[:, None] - t2) < 1e-5)
    if len(i) < 10:
        raise ValueError('Not enough matching timestamps to compare sampled TCP travel')
    return (len(i), length(np.asarray(first['measured_xyz_mm'])[i]),
            length(np.asarray(second['measured_xyz_mm'])[j]))


def reduction(before, after):
    return 100 * (before - after) / before if before else None


def compare(before_folder, after_folder, dest):
    before, old, old_summary = measure(before_folder)
    after, new, new_summary = measure(after_folder, optimized=True)
    if before['initial_scene_configuration'] != after['initial_scene_configuration']:
        raise ValueError('Scene configuration changed between runs')
    if before['execution_order'] != after['execution_order']:
        raise ValueError('Execution order changed between runs')
    rows, objects = [], []
    for first, second in zip(old, new, strict=True):
        if any(first[k] != second[k] for k in ('object', 'phase', 'arm')):
            raise ValueError('Object, phase or arm mismatch')
        count, sampled_before, sampled_after = common_measurements(first, second)
        row = {key: first[key] for key in ('object', 'arm', 'phase')}
        row.update(matched_feedback_samples=count, before_sampled_mm=sampled_before,
                   after_sampled_mm=sampled_after, sampled_reduction_pct=reduction(sampled_before, sampled_after),
                   plan_reduction_pct=reduction(first['length_mm'], second['length_mm']))
        for key in ('length_mm', 'commanded_mm', 'endpoint_mm', 'peak_z_mm', 'max_tracking_delta_mm',
                    'peak_target_speed_rad_s', 'moving_arm_excursion_rad', 'fixed_arm_excursion_rad',
                    'seconds', 'native_solve_s', 'native_trajectory_s', 'margin_rad', 'seeds', 'iterations',
                    'bounded_first', 'video_s', 'path_sha256'):
            row['before_' + key] = first[key]
            row['after_' + key] = second[key]
        rows.append(row)
    for obj in before['execution_order']:
        obj_rows = [x for x in rows if x['object'] == obj]
        values = {'object': obj, 'arm': obj_rows[0]['arm']}
        for tag, report in [('before', before), ('after', after)]:
            item = report['objects'][obj]
            grasp = item['grasp_selection']
            ev = item['evaluation']
            values.update({tag + '_' + k: v for k, v in dict(
                plan_mm=sum(x[tag + '_length_mm'] for x in obj_rows),
                sampled_mm=sum(x[tag + '_sampled_mm'] for x in obj_rows),
                xy_error_mm=ev['xy_error_mm'], lifted=item['physical_lifted'],
                in_tray=ev['inside_matching_tray'], valid_height=ev['height_valid'],
                grasp_source=grasp['source'], grasp_index=grasp['candidate_index'],
                confidence=grasp['confidence'], passed=ev['passed']).items()})
        values['plan_reduction_pct'] = reduction(values['before_plan_mm'], values['after_plan_mm'])
        objects.append(values)
    for tag, summary in [('before', old_summary), ('after', new_summary)]:
        for side in ('both', *ARMS):
            subset = [x for x in rows if x['arm'] == side or side == 'both']
            for name, field in [('plan_mm', 'length_mm'), ('sampled_mm', 'sampled_mm'),
                                ('commands_mm', 'commanded_mm'), ('solver_s', 'native_solve_s')]:
                summary[side + '_' + name] = sum(x[tag + '_' + field] for x in subset)
    summary_rows = [dict(metric=k, before=v, after=new_summary[k], change=new_summary[k]-v)
                    for k, v in old_summary.items()]
    dest.mkdir(exist_ok=True, parents=True)
    write_csv(dest / 'summary.csv', summary_rows)
    write_csv(dest / 'by_phase.csv', rows)
    write_csv(dest / 'by_object.csv', objects)
    result = dict(before_run=before_folder.name, after_run=after_folder.name,
                  scope='Only pick_approach and sort_transfer. Physical placements and safety checks cover the full run.',
                  feedback='Sum of consecutive sampled TCP distances within each phase at matching offsets. Excludes settling.',
                  scene_unchanged=True, same_esdf=before['nvblox']['esdf_sha256'] == after['nvblox']['esdf_sha256'],
                  before=old_summary, after=new_summary, objects=objects, phases=rows,
                  before_paths=old, after_paths=new)
    (dest / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    for side in ['both', *ARMS]:
        for metric in ('plan_mm', 'sampled_mm'):
            key = side + '_' + metric
            a, b = old_summary[key], new_summary[key]
            print(f'{key}: {a:.2f} -> {b:.2f}, reduction {reduction(a, b):.2f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    compare(args.before, args.after, args.dest)
