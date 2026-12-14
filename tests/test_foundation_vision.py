import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from t701_pick.foundation_vision import rigid, stereo_depth, top_grasp


def test_metric_disparity_and_invalid_pixels():
    depth = stereo_depth([20., 0, -1, np.nan, np.inf], 400., .05)
    np.testing.assert_allclose(depth, [1., 0, 0, 0, 0])


def test_camera_and_object_rotation_compose_in_world():
    world_camera = np.eye(4)
    world_camera[:3, :3] = Rotation.from_euler('xyz', [30, 10, 65], degrees=True).as_matrix()
    world_camera[:3, 3] = [.07, 0., .9]
    world_object = np.eye(4)
    world_object[:3, :3] = Rotation.from_euler('z', 37, degrees=True).as_matrix()
    world_object[:3, 3] = [.335, -.225, .116]
    result = top_grasp(world_camera, np.linalg.inv(world_camera) @ world_object)
    tcp = rigid(result['world_from_tcp'])
    np.testing.assert_allclose(tcp[:3, 1], world_object[:3, 1], atol=1e-7)
    np.testing.assert_allclose(tcp[:3, 0], [0, 0, -1], atol=1e-7)
    np.testing.assert_allclose(tcp[:3, 3], [.335, -.225, .126])


def test_reject_tilt_and_nonrigid_pose():
    tilted = np.eye(4)
    tilted[:3, :3] = Rotation.from_euler('x', 35, degrees=True).as_matrix()
    with pytest.raises(ValueError, match='tilt'):
        top_grasp(np.eye(4), tilted)
    with pytest.raises(ValueError, match='rigid'):
        rigid(np.diag([2., 1., 1., 1.]))
