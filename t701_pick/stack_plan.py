"""Sequential carton stacking from measured poses and model-selected grasps."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from t701_pick.dual_plan import SIDES, Segment

SIZE = np.array([.090,.0374,.032])


def flat_object_pose(reference, xy, center_z, yaw=0.):
    """Preserve the detected box symmetry while levelling its support face."""
    x=np.array([np.cos(yaw),np.sin(yaw),0.])
    if np.dot(x,np.asarray(reference)[:3,0]) < 0:
        x=-x
    z=np.array([0.,0.,1. if reference[2,2]>=0 else -1.])
    pose=np.eye(4);pose[:3,:3]=np.column_stack([x,np.cross(z,x),z])
    pose[:3,3]=[*xy,center_z]
    return pose


def stack_destination(bottom, top, *, gap=.002):
    """Top pose uses the newly observed support, never a spawn/GT transform."""
    yaw=np.arctan2(bottom[1,0],bottom[0,0])
    extent=float(np.abs(bottom[2,:3]) @ (SIZE/2))
    return flat_object_pose(top,bottom[:2,3],bottom[2,3]+extent+SIZE[2]/2+gap,yaw)


def destination_tcp(grasp, object_pose, target_object):
    return np.asarray(target_object) @ np.linalg.inv(object_pose) @ grasp


def scene_objects(poses, owners, active_name, grasp, *, held=False, sizes=None,stationary_static=False):
    result=[]
    for name,pose in poses.items():
        side=owners[name]
        size=np.asarray(sizes[name]) if sizes is not None else SIZE
        obj={'name':side+'_snack' if name==active_name else 'support_'+name,'position':pose[:3,3].tolist(),'rotation':pose[:3,:3].tolist(),
             'size':size.tolist(),'physical_size':size.tolist()}
        if name==active_name:
            obj.update(allow_gripper=side,held_by=side if held else None,
                       tcp_from_object=(np.linalg.inv(grasp)@pose).tolist())
        if stationary_static:obj['static']=not bool(obj.get('held_by'))
        result.append(obj)
    return result


class StackMotion:
    def __init__(self,arms,planner,q,gaps,poses,owners,table,*,clearance=.10,sizes=None,obstacles=(),release_gap=.075,open_after_park=False,pregrasp_opening=.075,stationary_static=False):
        self.arms=arms;self.planner=planner;self.q={s:np.array(q[s]).copy() for s in SIDES}
        self.gaps=dict(gaps);self.poses=poses;self.owners=owners;self.table=table;self.clearance=clearance
        self.ik_recoveries=[]
        self.sizes=sizes;self.obstacles=list(obstacles);self.release_gap=release_gap
        self.ready_q={s:np.asarray(q[s]).copy() for s in SIDES};self.open_after_park=open_after_park
        self.pregrasp_opening=pregrasp_opening
        self.stationary_static=stationary_static

    def phase(self,name,kind,object_name,grasp,target_object,*,pregrasp_q=None,predrop_q=None,vertical_q=None):
        side=self.owners[object_name];other='right' if side=='left' else 'left'
        current=self.arms[side].fk(self.q[side]);drop=destination_tcp(grasp,self.poses[object_name],target_object)
        target=(grasp if kind in ('descend','close') else drop).copy()
        if kind in ('approach','lift'):
            target=grasp.copy();target[2,3]+=self.clearance
        elif kind in ('transfer','retreat'):
            target=drop.copy();target[2,3]+=self.clearance
        held=kind in ('lift','transfer','lower','release')
        objects=scene_objects(self.poses,self.owners,object_name,grasp,held=held,sizes=self.sizes,stationary_static=self.stationary_static)+self.obstacles
        if kind=='retreat':
            # The released object now occupies its intended support pose.
            obj=next(o for o in objects if o['name']==side+'_snack')
            obj.update(position=target_object[:3,3].tolist(),rotation=target_object[:3,:3].tolist())
        path=[self.q[side].copy()]
        free=kind in ('approach','transfer','retreat','park')
        alphas=[1.] if free else np.linspace(0,1,25)[1:]
        rotations=Slerp([0,1],Rotation.from_matrix([current[:3,:3],target[:3,:3]]))
        for alpha in alphas:
            p=current[:3,3]*(1-alpha)+target[:3,3]*alpha
            r=rotations(alpha).as_matrix()
            if vertical_q is not None:
                if kind not in ('descend','lift','lower') or len(vertical_q)!=25 or not np.allclose(vertical_q[0],path[0],atol=.001):
                    raise ValueError('Unexpected SDK vertical path')
                next_q=np.asarray(vertical_q[len(path)])
            elif kind=='approach' and pregrasp_q is not None:
                next_q=np.asarray(pregrasp_q)
            elif kind in ('transfer','retreat') and predrop_q is not None:
                next_q=np.asarray(predrop_q)
            else:
                try:
                    next_q=self.arms[side].ik(p,r,path[-1],iterations=1000,qp_iterations=200)
                except RuntimeError as original:
                    if kind not in ('transfer','retreat'):
                        raise
                    # A valid contact branch can seed the same upper goal even
                    # when solving directly from the lifted posture fails.
                    # Neither the measured placement pose nor its height changes.
                    recovery={'phase':name,'strategy':'contact_first','original_error':str(original),
                              'target_tcp':target.tolist(),'attempts':[],'success':False}
                    self.ik_recoveries.append(recovery)
                    for seed_name,seed in [('current',path[-1]),('joint_midpoint',(self.arms[side].lower+self.arms[side].upper)/2),('reference',None)]:
                        try:
                            contact_q=self.arms[side].ik(drop[:3,3],drop[:3,:3],seed,iterations=1000,qp_iterations=200)
                            next_q=self.arms[side].ik(p,r,contact_q,iterations=1000,qp_iterations=200)
                            recovery['attempts'].append({'seed':seed_name,'success':True})
                            recovery.update(success=True,contact_q=contact_q.tolist(),above_q=next_q.tolist())
                            break
                        except RuntimeError as error:
                            recovery['attempts'].append({'seed':seed_name,'success':False,'error':str(error)})
                    if not recovery['success']:
                        raise RuntimeError(name+': contact-first placement IK exhausted all seeds') from original
            if not free and np.max(np.abs(next_q-path[-1]))>.15:
                raise RuntimeError(f'{name}: IK branch jump')
            path.append(next_q)
        paths={side:np.array(path),other:np.repeat(self.q[other][None],len(path),axis=0)}
        planned=self.planner.plan_paths(name,paths,self.gaps,objects,fixed_sides=(other,))
        width=.0374 if self.sizes is None else float(np.abs(self.poses[object_name][:3,:3].T@grasp[:3,1])@np.asarray(self.sizes[object_name]))
        nominal_width=.0374 if self.sizes is None else min(self.sizes[object_name][:2])
        end=dict(self.gaps);end[side]=max(.015,min(width,nominal_width)-.008) if kind in ('close','lift','transfer','lower') else (self.release_gap if kind in ('release','retreat') else self.pregrasp_opening)
        duration=(1.5 if kind in ('close','release') else 2.5)
        if free:
            duration=max(duration,np.max(np.abs(planned[side][-1]-planned[side][0]))/.45)
        segment=Segment(name,duration,planned,dict(self.gaps),end,objects)
        # DirectCuMotion already certified this joint polyline at <=3 mrad
        # with the same geometry. Resample only when the finger state changes.
        if any(abs(end[s]-self.gaps[s])>1e-9 for s in SIDES):
            check=self.arms[other].request('mesh_collision',states=segment.dense_states(),table=self.table,objects=objects)
            if not check['safe']:
                raise RuntimeError(f'{name}: mesh preflight failed {check}')
        self.q={s:planned[s][-1].copy() for s in SIDES};self.gaps=end
        return segment

    def park(self,name,side,ready):
        other='right' if side=='left' else 'left'
        paths={side:np.array([self.q[side],ready[side]]),other:np.repeat(self.q[other][None],2,axis=0)}
        objects=scene_objects(self.poses,self.owners,None,np.eye(4),sizes=self.sizes,stationary_static=self.stationary_static)+self.obstacles
        planned=self.planner.plan_paths(name,paths,self.gaps,objects,fixed_sides=(other,))
        duration=max(3.,np.max(np.abs(planned[side][-1]-planned[side][0]))/.45)
        end=dict(self.gaps)
        if self.open_after_park:end[side]=.075
        seg=Segment(name,duration/.8 if self.open_after_park else duration,planned,dict(self.gaps),end,objects,
                    schedule='open_at_goal' if self.open_after_park else 'synchronized')
        if self.open_after_park:
            check=self.arms[other].request('mesh_collision',states=seg.dense_states(),table=self.table,objects=objects)
            if not check['safe']:raise RuntimeError(name+': opening during park failed mesh validation '+str(check))
        self.q={s:planned[s][-1].copy() for s in SIDES}
        self.gaps=end
        return seg
