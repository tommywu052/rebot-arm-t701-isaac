"""Isaac Sim test fixture. Only injects disturbances and records evaluation data."""
import numpy as np


class Disturbances:
    def __init__(self):
        self.post = dict(name='added_test_post',position=[.269,-.104,.1575],size=[.018,.018,.115])
        self.moving = 'oreo_02'
        self.events = {}

    def step(self, stage, actors, name, phase, now):
        if name=='oreo_01' and phase=='pick_lift' and 'post' not in self.events:
            from t701_pick.isaac_scene import box
            box(stage,'/World/AddedPost',self.post['position'],self.post['size'],(.60,.38,.12))
            self.events['post']=dict(self.post,time_s=now,during=name,phase=phase)
        if name!='chips_02' or phase!='pick_lift':
            return
        if 'shift' not in self.events:
            self.events['shift']=dict(name=self.moving,time_s=now,during=name,phase=phase)
        shift=self.events['shift']
        if 'stop_s' in shift:
            return
        progress=min(1.,(now-shift['time_s'])/1.2)
        # External intervention on an ungrasped box. No attachment or pose
        # overrides during the actual robotic grasp, carry or release.
        xy=np.array([.36,.225])+np.array([-.046,-.052])*progress**2*(3.-2.*progress)
        actor=actors[self.moving]
        actor.set_world_poses(positions=np.array([[*xy,.1163]],dtype=np.float32))
        if progress>=1.:
            shift['stop_s']=now

    def observe_truth(self, actors, now):
        event=self.events.get('shift',{})
        if 'stop_s' in event and 'settled_position' not in event and now-event['stop_s']>1.:
            position,orientation=actors[self.moving].get_world_poses()
            event.update(settled_position=position.numpy()[0].tolist(),time_checked_s=now,
                         settled_quaternion_wxyz=orientation.numpy()[0].tolist())


def evaluate(trace,original,fixture,sizes,arm):
    """Time-gated post-hoc validation using the actual stage geometry."""
    from t701_pick.multi_evaluation import evaluate_unknown_obstacles
    time=fixture.events.get('post',{}).get('time_s',float('inf'))
    before=[x for x in trace if x['time_s']<time]
    after=[x for x in trace if x['time_s']>=time]
    checks=[evaluate_unknown_obstacles(before,original,sizes,arm),
            evaluate_unknown_obstacles(after,original+[fixture.post],sizes,arm)]
    return dict(passed=bool(before and after and all(c['passed'] for c in checks)),
                pose_trace_samples=len(trace),intervals=checks,
                robot_original_mesh_validation=dict(safe=all(c['robot_original_mesh_validation']['safe'] for c in checks),
                   samples=sum(c['robot_original_mesh_validation']['samples'] for c in checks)),
                payload_obb_overlaps=[p for c in checks for p in c['payload_obb_overlaps']],
                ground_truth_usage='post-hoc only, added post checked from insertion time')
