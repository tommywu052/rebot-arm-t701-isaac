"""Detect sustained carry deviation at policy replanning boundaries."""

import numpy as np
from scipy.spatial import cKDTree


class CarryReference:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            poses = data["arm_poses"]
            self.threshold_deg = float(data["threshold_deg"])
        if poses.ndim != 2 or poses.shape[1] != 14 or not len(poses):
            raise ValueError("The carry reference requires 14 measured joint angles per pose")
        if not np.isfinite(self.threshold_deg) or self.threshold_deg <= 0:
            raise ValueError("The carry deviation threshold must be positive and finite")
        self.tree = cKDTree(poses)

    def distance_deg(self, joints):
        distance, _ = self.tree.query(joints)
        return float(np.rad2deg(distance / np.sqrt(14)))


class CarryDeviation:
    def __init__(self, reference):
        self.reference = reference
        self.best_xy = None
        self.recent = []

    def observe(self, state, cubes, goals, lifted):
        if not lifted or np.any(state[14:] > .045) or np.any(cubes[:, 2] <= .1575):
            self.best_xy = None
            self.recent.clear()
            return None
        xy = np.linalg.norm(cubes[:, :2] - goals[:, :2], axis=1)
        if self.best_xy is None:
            self.best_xy = xy.copy()
        self.best_xy = np.minimum(self.best_xy, xy)
        rms = self.reference.distance_deg(state[:14])
        self.recent.append((xy.copy(), rms))
        self.recent = self.recent[-3:]
        if len(self.recent) < 3:
            return None
        xy_history = np.array([sample[0] for sample in self.recent])
        joint_history = np.array([sample[1] for sample in self.recent])
        moving_away = np.any((xy - self.best_xy > .01) & np.all(np.diff(xy_history, axis=0) > .001, axis=0))
        pose_drift = (np.all(joint_history > self.reference.threshold_deg)
                      and joint_history[-1] > joint_history[0] + .25)
        if not (moving_away or pose_drift):
            return None
        return {"moving_away": bool(moving_away), "pose_drift": bool(pose_drift),
                "xy_m": xy.tolist(), "xy_history_m": xy_history.tolist(),
                "best_xy_m": self.best_xy.tolist(), "joint_rms_deg": joint_history.tolist(),
                "expert_threshold_deg": self.reference.threshold_deg}
