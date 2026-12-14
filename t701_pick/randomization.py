"""Reproducible tabletop placements, independent of detection and IK outcomes."""
import numpy as np

LOWER_XY = np.array([.25, -.28])
UPPER_XY = np.array([.37, -.20])


def sample_positions(count=5, seed=20261206, min_distance=.035):
    if not 1 <= count <= 5:
        raise ValueError("This small tabletop region supports 1 to 5 separated trials")
    if not 0 <= min_distance <= .04:
        raise ValueError("Minimum separation must be between 0 and 0.04 m")
    rng = np.random.default_rng(seed)
    positions = []
    for _ in range(10000):
        point = rng.uniform(LOWER_XY, UPPER_XY)
        if all(np.linalg.norm(point - previous) >= min_distance for previous in positions):
            positions.append(point)
            if len(positions) == count:
                return positions
    raise RuntimeError("Could not sample sufficiently separated positions")
