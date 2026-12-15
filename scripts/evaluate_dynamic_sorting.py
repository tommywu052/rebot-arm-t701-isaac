"""Independent audit of an Isaac Sim interruption trial, using recorded data only.

The old and replacement paths are identified by the same digest as execute().
Obstacle truth and PhysX state are consulted here AFTER execution, never for planning.
"""
from pathlib import Path
import argparse
from collections import Counter
import csv
import hashlib
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from t701_pick.sdk_client import SDKArmClient
from t701_pick.native_esdf import NativeEsdf
from t701_pick.dual_plan import Segment, SNACK_TABLE


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def table(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as out:
        columns=list(dict.fromkeys(k for row in rows for k in row))
        writer=csv.DictWriter(out,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def payload_separation(sample,size,post):
    """Largest separating-axis gap in mm, a lower bound on box distance."""
    q=sample['quaternion_wxyz']
    r=Rotation.from_quat([*q[1:],q[0]]).as_matrix()
    v=np.subtract(post['position'],sample['position'])
    a=np.array(size)/2
    b=np.array(post['size'])/2
    axes=np.vstack([np.eye(3),r.T,*[np.cross(axis,r.T) for axis in np.eye(3)]])
    axes=axes[np.linalg.norm(axes,axis=1)>1e-8]
    axes/=np.linalg.norm(axes,axis=1)[:,None]
    return float(np.max(abs(axes@v)-abs(axes@r)@a-abs(axes)@b)*1000)


def check_path(arm,plan,post):
    """Replay only geometry. No state or motor commands are issued."""
    q=np.asarray(plan['path'])
    objects=[o for o in plan['objects'] if not o['name'].startswith('nvblox_obstacle_')]
    objects.append(dict(name=post['name'],size=post['size'],position=post['position'],static=True))
    segment=Segment('sort_transfer',1.,dict(left=q[:,:7],right=q[:,7:]),
                    plan['openings'],plan['openings'],objects)
    samples=segment.dense_states()
    return arm.request('mesh_collision',states=samples,table=SNACK_TABLE,objects=objects)


def signed_at(path,post):
    grid=NativeEsdf(path)
    point=np.asarray(post['position']).copy()
    point[2]=post['position'][2]+post['size'][2]/2-.01
    index=tuple(np.rint((point-grid.origin)/grid.resolution).astype(int))
    with np.load(path) as data:
        observed=bool(data['observed'][index])
    return dict(sample_world_m=point.tolist(),observed=observed,
                raw_nearest_mm=round(float(grid.values[index])*1000,3) if observed else None,
                sha256=grid.metadata['sha256'])


def audit(folder,out):
    out.mkdir(exist_ok=True,parents=True)
    r=read(folder/'sorting_report.json')
    dyn=r['dynamic']
    post=r['evaluation_only_disturbances']['post']
    moved=r['evaluation_only_disturbances']['shift']
    truth=read(folder/'evaluation_initial_ground_truth.json')
    frames=records(folder/'video_frames.jsonl')
    frame_times=np.array([x['time_s'] for x in frames])
    def video(t):
        return int(np.argmin(abs(frame_times-t)))/15
    updates=records(folder/'fusion/updates.jsonl')
    trace=read(folder/'evaluation_actual_trace.json')
    plans=read(folder/'direct_plans.json')
    manifest=read(folder/'overview_review_transform.json') if (folder/'overview_review_transform.json').exists() else None
    events=r['executed_segments']
    executed={(x['object'],x['phase']):x for x in events}
    transfers={}
    for p in plans:
        if p['success'] and p['phase']=='sort_transfer':
            key=hashlib.sha256(np.asarray(p['path'],dtype='<f8').tobytes()).hexdigest()
            transfers.setdefault(key,[]).append(p)
    rows=[]
    comparison=[]
    initial_candidates=read(folder/'graspgenx/grasps.json')['objects']
    motion=[x for x in updates if x['mode']=='motion']
    actual_obs=r['unknown_obstacle_evaluation']
    geometry=SDKArmClient(port=18712,timeout=180)
    assert geometry.metadata['hardware_initialized'] is False
    try:
        for name,obj in r['objects'].items():
            selection=obj['grasp_selection']
            ev=obj['evaluation']
            revision=obj['plan_revalidation']
            trigger=('source_shift' if name in dyn['moved'] else 'path_blocked') if revision['replanned'] else 'revalidated'
            candidate=initial_candidates[name]
            if name in dyn['moved']:
                candidate=read(folder/dyn['moved'][name]['observation']/'graspgenx/grasps.json')['objects'][name]
            tags=Counter(candidate['candidate_source'])
            ix=selection['candidate_index']
            assert candidate['candidate_source'][ix]==selection['source']
            assert abs(candidate['scores'][ix]-selection['confidence'])<1e-6
            transfer=executed[name,'sort_transfer']
            start=transfer['start_s']
            stop=start+transfer['seconds']
            samples=[x for x in trace if x['object']==name and start<=x['time_s']<=stop and x['time_s']>=post['time_s']]
            gap=min((payload_separation(s['object_pose'],obj['size_m'],post) for s in samples),default=None)
            rows.append(dict(object=name,arm=obj['arm'],tray=obj['target_plate'],decision=trigger,
                        grasp=selection['source'],confidence=selection['confidence'],diff_candidates=tags['diff'],
                        obb_candidates=tags['obb'],lifted=obj['physical_lifted'],inside=ev['inside_matching_tray'],
                        stable_height=ev['height_valid'],passed=ev['passed'],xy_error_mm=ev['xy_error_mm'],
                        added_post_transfer_samples=len(samples),payload_gap_lower_bound_mm=gap,
                        decision_video_s=revision['video_frame']/15,transfer_video_s=video(start),
                        recheck_or_replan_wall_s=revision['wall_s'],esdf_sha256=revision['esdf_sha256'],
                        executed_transfer_sha256=transfer['path_sha256']))
            if not revision['replanned']:
                continue
            old_digest=revision['old_sha256']['sort_transfer']
            new_digest=revision['new_sha256']['sort_transfer']
            assert new_digest==transfer['path_sha256'] and old_digest!=new_digest
            assert all(executed[name,k]['path_sha256']==v for k,v in revision['new_sha256'].items())
            old=transfers[old_digest][0]
            new=next(p for p in transfers[new_digest] if
                     p['plans'][0]['native']['nvblox_esdf_sha256']==revision['esdf_sha256'])
            check_old=check_path(geometry,old,post)
            check_new=check_path(geometry,new,post)
            compared=dict(object=name,decision=trigger,rejection=revision['reason'],
                          old_path_executed=old_digest==transfer['path_sha256'],
                          new_path_executed=new_digest==transfer['path_sha256'],
                          old_clear_of_added_post=check_old['safe'],new_clear_of_added_post=check_new['safe'],
                          old_first_pair=' / '.join(check_old.get('pair',[])),
                          old_first_collision_index=check_old.get('first_unsafe_sample'),
                          new_checked_states=check_new['samples'],
                          old_esdf=old['plans'][0]['native']['nvblox_esdf_sha256'],
                          new_esdf=new['plans'][0]['native']['nvblox_esdf_sha256'],
                          transfer_samples=len(samples),min_payload_gap_lower_bound_mm=gap)
            for tag in ('old','new'):
                pts=np.array(revision[tag+'_tcp'])*1000
                compared[tag+'_tcp_peak_z_mm']=float(pts[:,2].max())
                compared[tag+'_sampled_tcp_length_mm']=float(np.linalg.norm(np.diff(pts,axis=0),axis=1).sum())
            comparison.append(compared)
    finally:
        geometry.close()
    target=moved['name']
    shift=dyn['moved'][target]
    initial=np.asarray(truth[target]['position'])
    actual=np.asarray(moved['settled_position'])
    after=np.asarray(shift['after'])
    before=np.asarray(shift['before'])
    gt_delta=(actual-initial)[:2]
    xy_difference=(after[:2,3]-before[:2,3])-gt_delta
    q=moved['settled_quaternion_wxyz']
    actual_rotation=Rotation.from_quat([*q[1:],q[0]]).as_matrix()
    syms=[np.diag(sign) for sign in [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]]
    angle=min(Rotation.from_matrix(actual_rotation.T@after[:3,:3]@sym).magnitude() for sym in syms)
    changed=dict(object=target,actual_xy_shift_mm=float(np.linalg.norm(gt_delta)*1000),
                 measured_xy_shift_mm=shift['measured_shift_mm'],
                 shift_vector_error_mm=float(np.linalg.norm(xy_difference)*1000),
                 pose_xyz_error_mm=float(np.linalg.norm(after[:3,3]-actual)*1000),
                 orientation_error_symmetry_deg=float(np.rad2deg(angle)),candidates=shift['candidates'],
                 event_video_s=video(moved['time_s']),final_change_video_s=video(moved['stop_s']),
                 confirmed_video_s=video(shift['time_s']),pose_wall_s=shift['pose_wall_s'],grasp_wall_s=shift['grasp_wall_s'])
    def near(x):
        return np.linalg.norm(np.subtract(x['position'][:2],post['position'][:2]))<.025
    def seen(row):
        return row['time_s']>=post['time_s'] and any(near(x) for x in row['obstacles'])
    first=next((row for row in motion if seen(row)),None)
    alert=next((x for x in dyn['live_observations'] if x['time_s']>=post['time_s'] and any(near(o) for o in x['new'])),None)
    scan=next(row for row in dyn['scans'] if seen(row))
    obs=next(o for o in scan['obstacles'] if near(o))
    margins=(np.subtract(obs['size'],post['size'])/2-abs(np.subtract(obs['position'],post['position'])))*1000
    post_stats=dict(insert_video_s=video(post['time_s']),first_video_s=video(first['time_s']) if first else None,
               confirm_video_s=video(alert['time_s']) if alert else None,park_video_s=video(scan['time_s']),
               old_count=len(r['nvblox']['mapped_obstacles']),new_count=len(scan['obstacles']),
               delay_sim_s=first['time_s']-post['time_s'] if first else None,
               confirm_delay_sim_s=alert['time_s']-post['time_s'] if alert else None,
               confirmed_during_motion=bool(alert and alert['time_s']<scan['time_s']),
               checked_remaining_samples=alert['remaining_path_samples'] if alert else 0,
               xy_error_mm=float(np.linalg.norm(np.subtract(obs['position'][:2],post['position'][:2]))*1000),
               envelope_contains_actual=bool((margins>=-.001).all()),
               before=signed_at(folder/'nvblox/esdf.npz',post),
               after=signed_at(folder/'fusion'/scan['archive']/'esdf.npz',post))
    assert post_stats['after']['sha256']==scan['esdf_sha256']
    for i,scan_row in enumerate(dyn['scans']):
        if i+1<len(rows):
            assert rows[i+1]['esdf_sha256']==scan_row['esdf_sha256']
    blocked=[v for v in comparison if v['decision']=='path_blocked' and post['name'] in v['old_first_pair']]
    passed=bool(r['status']=='passed' and r['whole_task_preflight_passed'] and
              r['whole_task_preflight_observations_restored'] and r['recovery_passed'] and len(rows)==10
              and all(x['passed'] for x in rows) and actual_obs['passed'] and len(dyn['scans'])==10
              and post_stats['confirmed_during_motion'] and post_stats['envelope_contains_actual']
              and blocked and all(x['new_clear_of_added_post'] and x['new_path_executed'] for x in comparison)
              and any(v['decision']=='source_shift' and v['object']==target for v in comparison)
              and all(x['left_on_table'] for x in r['distractor_evaluation'].values()))
    summary=dict(attempt=folder.name,validated=passed,physical_placements=r['placed_count'],
                 lifted=sum(x['lifted'] for x in rows),xy_mean_mm=float(np.mean([x['xy_error_mm'] for x in rows])),
                 xy_max_mm=max(x['xy_error_mm'] for x in rows),replanned=[x['object'] for x in comparison],
                 gripper_and_payload_samples=actual_obs['pose_trace_samples'],post_obstacle_checks_passed=actual_obs['passed'],
                 payload_intersections=len(actual_obs['payload_obb_overlaps']),distractors=r['distractor_evaluation'],
                 motion_updates=len(motion),park_updates=len(dyn['scans']),distinct_esdfs=len({x['esdf_sha256'] for x in updates}),
                 motion_update_median_wall_s=float(np.median([x['wall_s'] for x in motion])),
                 frames=len(frames),video_s=len(frames)/15,plan_calls=r['planning']['native_calls'])
    if manifest:
        assert manifest['output_frames']==len(frames)
    history=[dict(frame=x['frame'],sim_s=x['time_s'],video_s=video(x['time_s']),mode=x['mode'],
                 during=x['object'],phase=x['phase'],views=x['views'],new_window=x['renew'],
                 measured_components=len(x['obstacles']),new_post_visible=seen(x),observed_voxels=x['observed'],
                 gpu_pipeline_s=x['gpu_pipeline_s'],wall_s=x['wall_s'],esdf_sha256=x['esdf_sha256'],
                 depth_sha256=x['depth_sha256'],scan=x['archive']) for x in updates]
    result=dict(summary=summary,obstacle=post_stats,shift=changed,recovery=comparison,items=rows,
            limitations=['Simulated RGB-D and physics. Simulation pauses for model inference and map updates.',
              'Old plans were checked offline only. Replanned and executed paths matched by digest.',
              'Payload gap is a sampled lower bound against the inserted post, not minimum robot clearance.',
              'Continuous head updates during motion, with three-view refresh and source re-registration at park.',
              'No claim of real-time or protective stopping capability. Unobserved voxels are not certified free.'])
    for filename,items in [('items',rows),('updates',history),('recovery',comparison),('shift',[changed]),
                         ('obstacle',[{k:v for k,v in post_stats.items() if not isinstance(v,dict)}])]:
        table(out/(filename+'.csv'),items)
    (out/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(summary,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    audit(args.folder,args.output)
