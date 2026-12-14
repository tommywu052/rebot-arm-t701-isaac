"""Frame contracts and pose-derived top grasps; no simulator ground truth input."""
import numpy as np


def rigid(value):
    t = np.asarray(value, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)):
        raise ValueError("Expected a rigid 4x4 transform")
    return t


def stereo_depth(disparity, fx, baseline):
    if not np.isfinite([fx, baseline]).all() or min(fx, baseline) <= 0:
        raise ValueError("Positive focal length and baseline required")
    disparity = np.asarray(disparity, dtype=float)
    depth = np.zeros(disparity.shape, dtype=np.float32)
    valid = np.isfinite(disparity) & (disparity > 0)
    depth[valid] = fx * baseline / disparity[valid]
    return depth


def top_grasp(world_from_optical, optical_from_object, size=(.09, .0374, .032)):
    """Follow estimated box yaw, reject tilted boxes; TCP +X down, Y closes.

    This bounded first stage accepts boxes resting on their local XY face.
    It does not claim arbitrary 6D grasp synthesis or collision validation.
    """
    pose = rigid(world_from_optical) @ rigid(optical_from_object)
    size = np.asarray(size, dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Invalid carton dimensions")
    if abs(pose[2, 2]) < np.cos(np.deg2rad(15)):
        raise ValueError("Carton tilt exceeds supported tabletop grasp range")
    closing = pose[:3, 1].copy()
    closing[2] = 0
    closing /= np.linalg.norm(closing)
    down = np.array([0., 0., -1.])
    tcp = np.eye(4)
    tcp[:3, :3] = np.column_stack((down, closing, np.cross(down, closing)))
    tcp[:3, 3] = pose[:3, 3] + [0, 0, .010]
    if size[1] + .016 > .075:
        raise ValueError("Carton exceeds configured gripper opening")
    return {"world_from_tcp": tcp.tolist(), "open_m": float(size[1] + .016),
            "close_m": float(max(0, size[1] - .008)),
            "status": "candidate_requires_ik_and_collision_validation"}
