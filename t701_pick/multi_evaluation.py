"""Post-hoc physical trace validation. Ground truth never feeds the planner."""
import numpy as np
from scipy.spatial.transform import Rotation

def boxes_intersect(center,rotation,size,other_center,other_size):
    a=np.asarray(size)/2;b=np.asarray(other_size)/2;r=np.asarray(rotation)
    delta=np.asarray(other_center)-center
    axes=[*np.eye(3),*r.T]
    axes.extend(np.cross(x,y) for x in np.eye(3) for y in r.T)
    for axis in axes:
        norm=np.linalg.norm(axis)
        if norm<1e-8:continue
        axis=axis/norm
        if abs(delta@axis)>=np.abs(r.T@axis)@a+np.abs(axis)@b-1e-6:return False
    return True

def evaluate_unknown_obstacles(samples,posts,sizes,arm):
    robot={'safe':True,'samples':0};payload_overlaps=[]
    for start in range(0,len(samples),128):
        batch=samples[start:start+128]
        check=arm.request('mesh_collision',states=[s['state'] for s in batch],objects=[dict(p,static=True) for p in posts])
        robot['samples']+=len(batch)
        if not check['safe']:
            robot.update(safe=False,first_violation=check,trace_index=start+check.get('first_unsafe_sample',0));break
    for i,sample in enumerate(samples):
        if 'object_pose' not in sample:continue
        q=np.asarray(sample['object_pose']['quaternion_wxyz']);r=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
        center=np.asarray(sample['object_pose']['position'])
        for post in posts:
            if boxes_intersect(center,r,sizes[sample['object']],post['position'],post['size']):
                payload_overlaps.append({'trace_index':i,'object':sample['object'],'post':post['name']})
    return {'passed':robot['safe'] and not payload_overlaps,'robot_original_mesh_validation':robot,
            'payload_obb_overlaps':payload_overlaps,'pose_trace_samples':len(samples),
            'ground_truth_usage':'post-hoc evaluation only; not a planning input'}
