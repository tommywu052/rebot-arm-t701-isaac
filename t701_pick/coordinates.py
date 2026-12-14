"""Explicit boundary for a future SDK backend; model angles are not motor angles."""
import numpy as np

SIGNS = {"left": np.array([1., -1., -1., 1., -1., -1., 1.]),
         "right": -np.ones(7)}


def model_to_motor(q, side):
    q = np.asarray(q, dtype=float)
    if q.shape != (7,) or not np.all(np.isfinite(q)):
        raise ValueError("Expected seven finite model joint angles")
    return q * SIGNS[side]


def motor_to_model(q, side):
    return model_to_motor(q, side)  # sign-only mapping is its own inverse
