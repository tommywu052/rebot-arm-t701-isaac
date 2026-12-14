"""Simulation-first pick-and-place plan. This does not provide collision planning."""
from dataclasses import dataclass
import numpy as np


# Tool local +X points down; local Y closes across the cube.
TOOL_DOWN = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])


@dataclass
class Waypoint:
    name: str
    position: np.ndarray
    opening: float  # total inner finger gap, meters
    seconds: float


def pick_plan(center, place, cube_size=.035, lift_height=.12):
    center, place = np.asarray(center, dtype=float), np.asarray(place, dtype=float)
    for point in (center, place):
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError("Invalid object position")
        if not (.20 <= point[0] <= .45 and -.36 <= point[1] <= -.08 and .09 <= point[2] <= .20):
            raise ValueError("Target outside the configured right-arm demo workspace")
    if not .07 <= lift_height <= .15:
        raise ValueError("Lift height must be between 0.07 and 0.15 m")
    lift = np.array([0, 0, lift_height])
    open_gap, closed_gap = .075, max(0., cube_size - .008)
    return [
        Waypoint("approach", center + lift, open_gap, 2.0),
        Waypoint("descend", center, open_gap, 1.8),
        Waypoint("close", center, closed_gap, 1.0),
        Waypoint("lift", center + lift, closed_gap, 1.8),
        Waypoint("transfer", place + lift, closed_gap, 2.0),
        Waypoint("lower", place, closed_gap, 1.8),
        Waypoint("release", place, open_gap, 1.0),
        Waypoint("retreat", place + lift, open_gap, 1.8),
    ]

