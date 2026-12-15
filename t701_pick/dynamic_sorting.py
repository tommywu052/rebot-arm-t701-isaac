"""Image association, map-change validation and automatic recovery in simulation.

No simulator handles or disturbance coordinates are accepted by these routines.
"""
from copy import deepcopy
import hashlib
import json
import time

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from t701_pick.multi_grasp_selection import select_for_tray
from t701_pick.multi_task_plan import revalidate_task_object


def associate(instances, poses, categories, pending, *, strict):
    """Associate by class and minimum total XY displacement, including placed copies."""
    found = list(instances.values())
    result = {}
    for category in {categories[n] for n in pending}:
        keys = [n for n in poses if categories[n]==category]
        observations = [v for v in found if v['category']==category]
        if not observations:
            continue
        cost = np.array([[np.linalg.norm(poses[n][:2,3]-v['center_measured'][:2])
                          for v in observations] for n in keys])
        for i,j in zip(*linear_sum_assignment(cost)):
            if cost[i,j] <= .105 and keys[i] in pending:
                result[keys[i]] = (float(cost[i,j]),observations[j])
    missing = set(pending)-result.keys()
    if missing and strict:
        raise RuntimeError('Cannot safely associate pending objects: '+str(sorted(missing)))
    return result


def changed_objects(associations, threshold=.015):
    return {name:row for name,row in associations.items() if row[0]>threshold}


def refresh_sources(changes, directory, rgb, depth, k, optical, poses, sizes, categories,
                    owners, candidates, infer, linux, root, runtime):
    """Register changed objects and regenerate grasps from new images, before reuse."""
    if not changes:
        return {}
    directory.mkdir()
    np.savez_compressed(directory/'observation.npz',rgb=rgb,depth_m=depth,K=k,world_from_optical=optical)
    np.save(directory/'selected_depth.npy',depth)
    instances=[]
    for name,(_,obs) in changes.items():
        mask=directory/(name+'_mask.png')
        Image.fromarray(obs['mask'].astype('uint8')*255).save(mask)
        instances.append(dict(name=name,category=categories[name],size_m=sizes[name],mask=linux(mask)))
    (directory/'instances.json').write_text(json.dumps(instances))
    began=time.monotonic()
    infer('run_snack_foundation.py',['pose','--repo',linux(root/'external/FoundationPose'),
          '--capture',linux(directory),'--instances',linux(directory/'instances.json'),
          '--output',linux(directory/'pose')],directory.name+'-pose.log')
    estimated=json.loads((directory/'pose/report.json').read_text())['objects']
    pose_s=time.monotonic()-began
    began=time.monotonic()
    infer('run_t701_graspgenx.py',['--capture',linux(directory),'--poses',linux(directory/'pose/report.json'),
          '--checkpoint-root',runtime+'/graspgenx_checkpoints','--gripper',linux(root/'config/t701_graspgenx.json'),
          '--output',linux(directory/'graspgenx')],directory.name+'-grasps.log')
    proposals=json.loads((directory/'graspgenx/grasps.json').read_text())['objects']
    records={}
    for name,(distance,obs) in changes.items():
        pose=optical@np.asarray(estimated[name]['optical_from_object'])
        if not np.isfinite(pose).all() or np.linalg.norm(pose[:2,3]-obs['center_measured'][:2])>.015:
            raise RuntimeError('Pose and measured object disagree at '+name)
        records[name]=dict(before=poses[name].tolist(),after=pose.tolist(),mask_delta_mm=1000*distance,
                           measured_shift_mm=float(np.linalg.norm(pose[:2,3]-poses[name][:2,3])*1000),
                           candidates=len(proposals[name]['scores']),pose_wall_s=pose_s,
                           grasp_wall_s=time.monotonic()-began,observation=directory.name)
        poses[name]=pose
        owners[name]='left' if pose[1,3]>0 else 'right'
        candidates[name]=proposals[name]
    return records


def unmatched(new, previous, distance=.025):
    return [obj for obj in new if all(np.linalg.norm(np.subtract(obj['position'][:2],old['position'][:2]))
                                       >distance for old in previous)]


def motion_guard(motion, name, segments, segment, new_obstacles):
    """Check remaining current-arm path against new geometry before advancing."""
    start=next(i for i,s in enumerate(segments) if s is segment)
    samples=0
    for item in segments[start:]:
        states=item.dense_states()
        samples+=len(states)
        objects=item.objects+new_obstacles
        check=motion.arms[motion.owners[name]].request('mesh_collision',states=states,
                                                        table=motion.table,objects=objects)
        if not check['safe']:
            raise RuntimeError('Live obstacle intersects active motion. Simulation halted: '+str(check))
        item.objects=objects
    return samples


def transfer_points(motion,name,segments):
    segment=next(v for v in segments if v.phase=='sort_transfer')
    side=motion.owners[name]
    path=segment.paths[side]
    return np.asarray([motion.arms[side].fk(path[i])[:3,3] for i in np.linspace(0,len(path)-1,64,dtype=int)])


def signature(segments):
    return {s.phase:hashlib.sha256(np.column_stack([s.paths['left'],s.paths['right']]).astype('<f8').tobytes()).hexdigest()
            for s in segments}


def recover(motion, name, original, moved, proposals, tray, slot):
    """Never execute cached object or obstacle geometry after a scene change."""
    started=time.monotonic()
    plan=deepcopy(original)
    rejected=None
    if moved:
        rejected='source_pose_changed'
    else:
        for segment in plan['segments']:
            segment.objects=[o for o in segment.objects if not o['name'].startswith('nvblox_obstacle_')]
            segment.objects.extend(deepcopy([o for o in motion.obstacles if o['name'].startswith('nvblox_obstacle_')]))
        try:
            segments,check=revalidate_task_object(motion,name,plan,strict_cache=True)
        except RuntimeError as err:
            rejected=str(err)
    if rejected:
        # Try the proven grasp first on a new obstacle map. A stale source
        # always requires re-selection from fresh GraspGen-X point clouds.
        from t701_pick.multi_grasp_selection import preflight_pick_place
        segments=None
        if not moved:
            try:
                segments=preflight_pick_place(motion,name,plan['grasp'],plan['target'],plan['selection'])
            except RuntimeError as exc:
                rejected+=' | first replan rejected: '+str(exc)
        if segments is None:
            grasp,selection,target=select_for_tray(proposals,name,motion,tray,slot)
            plan.update(grasp=grasp,selection=selection,target=target)
            segments=motion.pending_segments
        old=transfer_points(motion,name,original['segments'])
        new=transfer_points(motion,name,segments)
        check=dict(cached_native_plan_revalidated=False,replanned=True,reason=rejected,
                   old_tcp=old.tolist(),new_tcp=new.tolist(),old_sha256=signature(original['segments']),
                   new_sha256=signature(segments),old_grasp=original['grasp'].tolist(),new_grasp=plan['grasp'].tolist(),
                   old_trajectory_executed=False)
    check.update(esdf_sha256=motion.planner.core.esdf.metadata['sha256'],wall_s=time.monotonic()-started)
    plan['segments']=segments
    motion.pending_segments=segments
    return plan,check
