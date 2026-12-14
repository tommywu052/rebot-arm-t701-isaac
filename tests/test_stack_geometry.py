import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from t701_pick.stack_plan import stack_destination,flat_object_pose,destination_tcp,scene_objects
from t701_pick.stack_evaluation import evaluate_stack

def pose(x=.30,y=.30,z=.116):
    m=np.eye(4);m[:3,3]=[x,y,z];return m

def evaluate(bottom=None,top=None,history=None,lifted=True):
    b=pose() if bottom is None else bottom;t=pose(z=.148) if top is None else top
    h={n:np.repeat(m[None,:3,3],30,axis=0).tolist() for n,m in [('bottom',b),('top',t)]} if history is None else history
    return evaluate_stack(b,t,h,pose()[:3,3],lifted=lifted)

def test_two_supported_released_boxes_are_a_valid_stack():
    result=evaluate()
    assert result['passed'];assert result['overlap_fraction']==pytest.approx(1.)

def test_floating_box_cannot_count_as_a_stack():
    result=evaluate(top=pose(z=.168))
    assert not result['passed'];assert not result['checks']['support_contact']

def test_overhanging_short_edge_fails_support_and_center_checks():
    result=evaluate(top=pose(y=.312,z=.148))
    assert not result['passed'];assert result['overlap_fraction']<.70

def test_motion_after_release_is_not_stable():
    h={'bottom':[pose()[:3,3].tolist()]*30,'top':[pose(z=.148)[:3,3].tolist()]*30}
    h['top'][0]=[.304,.30,.148]
    assert not evaluate(history=h)['checks']['stable_3s']

def test_bottom_cannot_be_pushed_to_a_new_location():
    assert not evaluate(bottom=pose(x=.308),top=pose(x=.308,z=.148))['checks']['bottom_not_displaced']

def test_pose_or_trajectory_alone_is_not_physical_success():
    assert not evaluate(lifted=False)['passed']

def test_support_pose_sets_height_and_yaw_from_measurement():
    b=pose();b[:3,:3]=Rotation.from_euler('z',27,degrees=True).as_matrix()
    t=pose(y=.18);t[:3,:3]=Rotation.from_euler('xyz',[180,0,-12],degrees=True).as_matrix()
    original=t.copy();dest=stack_destination(b,t,gap=.002)
    np.testing.assert_allclose(t,original)
    np.testing.assert_allclose(dest[:2,3],b[:2,3])
    assert dest[2,3]==pytest.approx(.150)
    assert abs(np.dot(dest[:3,0],b[:3,0]))==pytest.approx(1.)
    assert np.linalg.det(dest[:3,:3])==pytest.approx(1.)
    grasp=pose(y=.18,z=.126);grasp[:3,:3]=Rotation.from_euler('y',90,degrees=True).as_matrix()
    np.testing.assert_allclose(np.linalg.inv(dest)@destination_tcp(grasp,t,dest),np.linalg.inv(t)@grasp,atol=1e-12)

def test_single_held_box_does_not_attach_its_support():
    objects=scene_objects({'oreo':pose(y=.18),'chips':pose()},{'oreo':'left','chips':'left'},'oreo',pose(y=.18,z=.126),held=True)
    assert len({o['name'] for o in objects})==2
    assert [o['name'] for o in objects if o.get('held_by')]==['left_snack']
    support=next(o for o in objects if o['name']=='support_chips')
    assert 'allow_gripper' not in support and 'held_by' not in support
