"""Coordinate geometry shared by perception and simulation, without IK code."""
import numpy as np


def optical_pose(eye, target):
    """T_world_optical; optical axes x right, y down, z forward."""
    eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
    if eye.shape != (3,) or target.shape != (3,) or not np.all(np.isfinite([eye, target])):
        raise ValueError("Invalid camera pose")
    forward = target - eye
    if np.linalg.norm(forward) < 1e-8:
        raise ValueError("Camera eye and target must differ")
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((right, down, forward))
    transform[:3, 3] = eye
    return transform
