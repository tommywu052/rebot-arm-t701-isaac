"""Stage a complete native plan, then revalidate it after pose observations."""
from copy import deepcopy
import numpy as np
from t701_pick.multi_grasp_selection import select_for_tray,preflight_pick_place


def stage_task(motion,order,candidates,trays,categories,progress=None):
    initial_q={s:q.copy() for s,q in motion.q.items()};initial_gaps=dict(motion.gaps)
    initial_poses={n:p.copy() for n,p in motion.poses.items()};counts=dict.fromkeys(trays,0);plans={}
    try:
        for name in order:
            if progress:progress(name,None)
            category=categories[name]
            grasp,selection,target=select_for_tray(candidates[name],name,motion,trays[category],counts[category])
            plans[name]={'grasp':grasp.copy(),'selection':selection,'target':target.copy(),
                         'segments':deepcopy(motion.pending_segments)}
            for segment in motion.pending_segments:
                motion.q={s:segment.paths[s][-1].copy() for s in motion.q};motion.gaps=dict(segment.end_gaps)
            motion.poses[name]=target.copy();counts[category]+=1
            if progress:progress(name,plans[name])
        return plans
    finally:
        motion.q=initial_q;motion.gaps=initial_gaps
        motion.poses.clear();motion.poses.update(initial_poses)


def revalidate_task_object(motion,name,plan,*,strict_cache=False):
    """Use current observed support poses; never uses simulation truth."""
    segments=deepcopy(plan['segments'])
    try:
        for segment in segments:
            for obj in segment.objects:
                if not obj['name'].startswith('support_'):continue
                support=obj['name'][8:]
                # The object being placed has not been released yet. Its park
                # collision geometry retains the checked destination pose.
                if support==name or support not in motion.poses:continue
                pose=motion.poses[support]
                obj.update(position=pose[:3,3].tolist(),rotation=pose[:3,:3].tolist())
            guard=motion.arms[motion.owners[name]].request('mesh_collision',states=segment.dense_states(),
                                                         table=motion.table,objects=segment.objects)
            if not guard['safe']:raise RuntimeError(segment.phase+': current observed geometry rejected cached plan '+str(guard))
        return segments,{'cached_native_plan_revalidated':True,'replanned':False}
    except RuntimeError as error:
        if strict_cache:
            raise
        # Replan the same scored grasp and target against the latest observations.
        segments=preflight_pick_place(motion,name,plan['grasp'],plan['target'],plan['selection'])
        return segments,{'cached_native_plan_revalidated':False,'replanned':True,'reason':str(error)}
