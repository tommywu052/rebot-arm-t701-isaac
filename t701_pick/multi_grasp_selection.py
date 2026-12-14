"""Select a scored model grasp feasible at both pickup and packed tray slot."""
import numpy as np
from t701_pick.snack_plan import select_grasp
from t701_pick.stack_plan import flat_object_pose,destination_tcp,scene_objects
from t701_pick.dual_plan import state_of,SIDES,Segment

def preflight_pick_place(motion,name,grasp,target,selection):
    """Plan and validate the entire manipulation before any physics command."""
    q={s:np.asarray(v).copy() for s,v in motion.q.items()};gaps=dict(motion.gaps)
    pose=motion.poses[name].copy();release=motion.release_gap;segments=[]
    try:
        motion.release_gap=.042 if max(motion.sizes[name])>.06 else .040
        if motion.pregrasp_opening<.075:
            end=dict(motion.gaps);end[motion.owners[name]]=motion.pregrasp_opening
            paths={s:np.repeat(motion.q[s][None],2,axis=0) for s in SIDES}
            objects=scene_objects(motion.poses,motion.owners,None,np.eye(4),sizes=motion.sizes,stationary_static=motion.stationary_static)+motion.obstacles
            segment=Segment('pick_preshape',.7,paths,dict(motion.gaps),end,objects)
            guard=motion.arms[motion.owners[name]].request('mesh_collision',states=segment.dense_states(),table=motion.table,objects=objects)
            if not guard['safe']:raise RuntimeError('pick_preshape: mesh guard rejected '+str(guard))
            motion.gaps=end;segments.append(segment)
        for kind in ('approach','descend','close','lift','transfer','lower','release','retreat'):
            prefix='pick_' if kind in ('approach','descend','close','lift') else 'sort_'
            segments.append(motion.phase(prefix+kind,kind,name,grasp,target,pregrasp_q=selection['pregrasp_q'],
                predrop_q=selection.get('placement_validation',{}).get('above_q')))
        motion.poses[name]=target.copy()
        segments.append(motion.park('park',motion.owners[name],motion.ready_q))
        return segments
    finally:
        motion.q=q;motion.gaps=gaps;motion.poses[name]=pose;motion.release_gap=release

def flat_cube_pose(reference,xy,center_z,yaw):
    """Level the observed support axis, preserving cubic axis permutations."""
    reference=np.asarray(reference);vertical=int(np.argmax(np.abs(reference[2,:3])))
    horizontal=next(i for i in range(3) if i!=vertical);remaining=3-vertical-horizontal
    rotation=np.zeros((3,3));rotation[:,horizontal]=[np.cos(yaw),np.sin(yaw),0.]
    rotation[:,vertical]=[0.,0.,np.sign(reference[2,vertical])]
    rotation[:,remaining]=np.cross(rotation[:,horizontal],rotation[:,vertical])
    if np.linalg.det(rotation)<0:rotation[:,remaining]*=-1
    result=np.eye(4);result[:3,:3]=rotation;result[:3,3]=[*xy,center_z]
    return result

def select_for_tray(candidates,name,motion,tray,slot_index):
    side=motion.owners[name];arm=motion.arms[side];pose=motion.poses[name]
    size=motion.sizes[name];carton=max(size)>.06;accepted={}
    slot=tray['slots'][slot_index]
    def validate_variant(grasp,metadata):
        # Cube symmetries permit two support-face yaw choices without changing
        # its footprint. Cartons retain the precomputed non-overlapping packing.
        yaws=[tray['yaw']] if carton else [0.,np.pi/2,np.pi,3*np.pi/2]
        diagnostics=[]
        for yaw in yaws:
            target=(flat_object_pose if carton else flat_cube_pose)(pose,slot,.104+size[2]/2+.002,yaw)
            drop=destination_tcp(grasp,pose,target)
            for seed_name,seed in [('pickup',metadata['pregrasp_q']),('reference',None),('midpoint',(arm.lower+arm.upper)/2)]:
                try:
                    contact=arm.ik(drop[:3,3],drop[:3,:3],seed,iterations=1000,qp_iterations=0)
                    above=arm.ik(drop[:3,3]+[0,0,.10],drop[:3,:3],contact,iterations=1000,qp_iterations=0)
                    objects=scene_objects(motion.poses,motion.owners,name,grasp,held=True,sizes=motion.sizes,stationary_static=getattr(motion,'stationary_static',False))+motion.obstacles
                    qs=[]
                    for active in (contact,above):
                        q=dict(motion.q);q[side]=active
                        gap=dict(motion.gaps);gap[side]=max(.015,min(metadata['projected_width_m'],min(size[:2]))-.008)
                        qs.append(state_of(q,gap))
                    check=arm.request('mesh_collision',states=qs,table=motion.table,objects=objects)
                    if not check['safe']:
                        diagnostics.append({'yaw':float(yaw),'seed':seed_name,'mesh':check});continue
                    validation={'yaw_rad':float(yaw),'seed':seed_name,'contact_q':contact.tolist(),'above_q':above.tolist(),'mesh_safe':True}
                    metadata['placement_validation']=validation
                    if hasattr(motion,'phase'):
                        try:
                            accepted['segments']=preflight_pick_place(motion,name,grasp,target,metadata)
                        except RuntimeError as error:
                            # A pickup-path failure is independent of the tray
                            # yaw/placement seed. Move to another model grasp.
                            detail={'yaw':float(yaw),'path_error':str(error)}
                            if 'pick_' in str(error) or 'support_' in str(error):return False,detail
                            diagnostics.append(detail);break
                    accepted['target']=target
                    return True,validation
                except RuntimeError as error:
                    diagnostics.append({'yaw':float(yaw),'seed':seed_name,'error':str(error)})
        if getattr(motion,'diagnostic',False):
            print(name,metadata['candidate_index'],diagnostics[-1] if diagnostics else 'empty',flush=True)
        return False,diagnostics
    def validate(grasp,metadata):
        passed,detail=validate_variant(grasp,metadata)
        if passed:return passed,detail
        # Parallel fingers permit a 180-degree rotation about the approach
        # axis. A source-IK solution alone must not hide a safer arm posture.
        alternative=grasp.copy();alternative[:3,1:3]*=-1
        attempts=[{'primary':detail}]
        for seed_name,seed in [('current',motion.q[side]),('reference',None),('midpoint',(arm.lower+arm.upper)/2)]:
            try:
                contact=arm.ik(alternative[:3,3],alternative[:3,:3],seed,iterations=1000,qp_iterations=0)
                above=arm.ik(alternative[:3,3]+[0,0,.10],alternative[:3,:3],contact,iterations=1000,qp_iterations=0)
                metadata['pregrasp_q']=np.asarray(above).tolist()
                metadata['finger_symmetry_retried_after_path_validation']=True
                passed,other=validate_variant(alternative,metadata)
                if passed:
                    grasp[:]=alternative
                    metadata['ik_seed_strategy']='alternative_finger_symmetry_'+seed_name
                    return True,other
                attempts.append({'alternative':other});break
            except RuntimeError as error:attempts.append({'source_seed':seed_name,'error':str(error)})
        return False,attempts
    grasp,metadata=select_grasp(candidates,pose,arm=arm,initial_q=motion.q[side],object_size=size,placement_validator=validate,ik_qp_iterations=0,
                               max_opening=min(size[:2])+.002,contact_offset_m=.012 if carton else .020)
    metadata['selection_ik_mode']='vendor SDK DLS with joint bounds and original-mesh endpoint checks'
    if 'segments' in accepted:motion.pending_segments=accepted['segments']
    return grasp,metadata,accepted['target']
