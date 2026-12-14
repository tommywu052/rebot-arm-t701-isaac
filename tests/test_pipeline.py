from pathlib import Path

import numpy as np
import pytest

from t701_pick.kinematics import Arm, optical_pose
from t701_pick.perception import detect_red_cube
from t701_pick.task import TOOL_DOWN, pick_plan
from t701_pick.coordinates import model_to_motor, motor_to_model
from t701_pick.randomization import sample_positions, LOWER_XY, UPPER_XY

ROOT = Path(__file__).resolve().parents[1]


def test_optical_frame_is_right_handed_and_looks_at_target():
    transform = optical_pose([0, 0, .8], [.3, -.2, .1])
    rotation = transform[:3, :3]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.)
    target_optical = rotation.T @ (np.array([.3, -.2, .1]) - transform[:3, 3])
    np.testing.assert_allclose(target_optical[:2], [0, 0], atol=1e-12)
    assert target_optical[2] > 0


def test_rgbd_localization_and_invalid_depth():
    # Downward camera, optical x=world x, optical y=-world y.
    transform = np.diag([1., -1., -1., 1.])
    transform[:3, 3] = [.3, -.2, .8]
    k = np.array([[400., 0, 40], [0, 400., 30], [0, 0, 1]])
    rgb = np.zeros((60, 80, 3), dtype=np.uint8)
    rgb[20:41, 30:51] = [220, 10, 10]
    depth = np.full((60, 80), np.nan)
    depth[20:41, 30:51] = .665
    result = detect_red_cube(rgb, depth, k, transform, .1, .035)
    np.testing.assert_allclose(result.position, [.3, -.2, .1175], atol=1e-6)
    # Isaac 6.0.1 returns image-plane depth with a singleton channel.
    result_channel = detect_red_cube(rgb, depth[..., None], k, transform, .1, .035)
    np.testing.assert_allclose(result_channel.position, result.position)
    depth[:] = np.inf
    with pytest.raises(ValueError, match="No red"):
        detect_red_cube(rgb, depth, k, transform, .1, .035)


def test_plan_rejects_unreachable_workspace_before_commands():
    with pytest.raises(ValueError, match="workspace"):
        pick_plan([1., 0, .1], [.3, -.2, .1175])
    plan = pick_plan([.3, -.22, .1175], [.3, -.12, .1175])
    assert [point.name for point in plan] == [
        "approach", "descend", "close", "lift", "transfer", "lower", "release", "retreat"]
    assert plan[3].position[2] > plan[2].position[2] + .1


def test_reference_fk_matches_known_t701_initial_pose():
    path = ROOT / "external/reBot-Arm-T701-SDK-main/T701-HT_URDF/urdf/T701-HT-gripper.urdf"
    if not path.exists():
        pytest.skip("Fetch upstream assets first")
    arm = Arm(path)
    q = np.array([-.90698544, -.81427503, 1.05185460, -1.56199368,
                  -1.13572056, -.63056772, 3.13892936])
    pose = arm.fk(q)
    np.testing.assert_allclose(pose[:3, 3], [.30, -.22, .2375], atol=.002)
    np.testing.assert_allclose(pose[:3, :3], TOOL_DOWN, atol=.035)
    assert np.all(q >= arm.lower) and np.all(q <= arm.upper)


def test_motor_model_mapping_preserves_joint_order_and_roundtrips():
    q = np.arange(7, dtype=float) / 10
    np.testing.assert_allclose(model_to_motor(q, "right"), -q)
    np.testing.assert_allclose(model_to_motor(q, "left"), q * [1, -1, -1, 1, -1, -1, 1])
    for side in ("left", "right"):
        np.testing.assert_allclose(motor_to_model(model_to_motor(q, side), side), q)


def test_randomized_trials_are_reproducible_separated_and_on_table():
    positions = np.array(sample_positions(5, 20261206))
    np.testing.assert_array_equal(positions, sample_positions(5, 20261206))
    assert np.all(positions >= LOWER_XY) and np.all(positions <= UPPER_XY)
    distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
    assert np.min(distances[np.triu_indices(5, 1)]) >= .035
    assert not np.array_equal(positions, sample_positions(5, 10))
    with pytest.raises(ValueError):
        sample_positions(6)
