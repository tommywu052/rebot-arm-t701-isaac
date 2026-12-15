import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from t701_pick.snack_segmentation import segment_snacks
from t701_pick.snack_plan import select_grasp


def test_carton_labels_follow_model_output_not_pixel_colors(monkeypatch):
    rgb = np.zeros((60, 60, 3), dtype=np.uint8)
    rgb[:30] = [20, 30, 200]
    rgb[30:] = [220, 190, 20]
    masks = [np.indices((60,60))[0] >= 30, np.indices((60,60))[0] < 30]
    result = {n: dict(category=n,mask=m) for n,m in zip(('oreo','chips'),masks)}
    monkeypatch.setattr('t701_pick.snack_segmentation.single_frame', lambda *a,**kw: result)
    found = segment_snacks(rgb, np.ones((60,60)), np.eye(3), np.eye(4))
    np.testing.assert_array_equal(found['oreo']['mask'], masks[0])
    result['second'] = result['oreo']
    with pytest.raises(ValueError, match='exactly one'):
        segment_snacks(rgb, np.ones((60,60)), np.eye(3), np.eye(4))


def test_selection_retains_model_yaw_and_reports_center_refinement():
    world_object = np.eye(4)
    world_object[:3, :3] = Rotation.from_euler('z', 28, degrees=True).as_matrix()
    world_object[:3, 3] = [.32, -.23, .116]
    yaw = world_object[:3, :3]
    candidate = np.eye(4)
    candidate[:3, :3] = yaw @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    candidate[:3, 3] = [.32, -.23, .130]
    result, metrics = select_grasp({'scores': [.81], 'world_from_tcp': [candidate.tolist()],
                                    'candidate_source': ['diff']}, world_object)
    np.testing.assert_allclose(result[:3, :3], candidate[:3, :3])
    assert metrics['confidence'] == .81
    assert metrics['contact_refinement_m'] == pytest.approx(.004)


def test_rotated_box_uses_projected_gripper_width():
    object_pose = np.eye(4)
    object_pose[:3,:3] = Rotation.from_euler('z',30,degrees=True).as_matrix()
    object_pose[:3,3] = [.32,-.23,.116]
    grasp = np.eye(4)
    grasp[:3,:3] = Rotation.from_euler('z',18,degrees=True).as_matrix() @ np.array([[0,0,1],[0,1,0],[-1,0,0]])
    grasp[:3,3] = [.32,-.23,.126]
    _, metrics = select_grasp({'scores':[.9], 'world_from_tcp':[grasp.tolist()], 'candidate_source':['obb']},object_pose)
    assert .05 < metrics['projected_width_m'] < .065
    grasp[:3,:3] = Rotation.from_euler('z',-60,degrees=True).as_matrix() @ np.array([[0,0,1],[0,1,0],[-1,0,0]])
    with pytest.raises(ValueError, match='projected carton width'):
        select_grasp({'scores':[.9], 'world_from_tcp':[grasp.tolist()], 'candidate_source':['obb']},object_pose)
