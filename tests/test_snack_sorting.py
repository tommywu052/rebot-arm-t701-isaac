import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from t701_pick.snack_segmentation import segment_snacks
from t701_pick.snack_plan import select_grasp


def test_classification_follows_image_color_when_positions_swap():
    # Optical X/Y are world X/Y here; table foreground is still measured depth.
    k = np.array([[100., 0, 0], [0, 100., 0], [0, 0, 1.]])
    transform = np.eye(4)
    transform[2, 3] = -.87
    transform[1, 3] = -.04
    depth = np.zeros((60, 60))
    depth[18:25, 28:35] = 1.
    rgb = np.zeros((60, 60, 3), dtype=np.uint8)
    # Increase the second component to pass the minimum size.
    depth[29:36, 28:35] = 1.
    rgb[18:25, 28:35] = [20, 30, 200]
    rgb[29:36, 28:35] = [220, 190, 20]
    first = segment_snacks(rgb, depth, k, transform)
    rgb[18:25, 28:35] = [220, 190, 20]
    rgb[29:36, 28:35] = [20, 30, 200]
    second = segment_snacks(rgb, depth, k, transform)
    assert np.mean(np.where(first['oreo']['mask'])[0]) < np.mean(np.where(first['chips']['mask'])[0])
    assert np.mean(np.where(second['oreo']['mask'])[0]) > np.mean(np.where(second['chips']['mask'])[0])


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
