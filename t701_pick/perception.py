"""A deliberately bounded detector: one red, axis-aligned tabletop cuboid.

Uses rendered RGB and image-plane depth only, never object/segmentation labels.
This is color detection, not semantic recognition of arbitrary objects.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import label


@dataclass
class Detection:
    position: np.ndarray
    pixels: int
    bounds_uv: tuple


def detect_color_cube(rgb, depth, intrinsics, world_from_optical, table_z, cube_size, color="red"):
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.shape[:2] != depth.shape:
        raise ValueError("RGB and depth must be aligned and have the same resolution")
    k = np.asarray(intrinsics, dtype=float)
    transform = np.asarray(world_from_optical, dtype=float)
    if k.shape != (3, 3) or transform.shape != (4, 4) or not np.all(np.isfinite(k)) or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Invalid camera calibration")
    rotation = transform[:3, :3]
    if (not np.all(np.isfinite(transform))
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-5)):
        raise ValueError("Camera extrinsic must be a rigid optical-to-world transform")
    colors = rgb[..., :3].astype(float)
    channel = {"red": 0, "blue": 2}[color]
    others = [index for index in range(3) if index != channel]
    mask = ((colors[..., channel] > 70) & (colors[..., channel] > colors[..., others[0]] * 1.6)
            & (colors[..., channel] > colors[..., others[1]] * 1.6)
            & np.isfinite(depth) & (depth > .05) & (depth < 3.0))
    components, count = label(mask)
    if not count:
        raise ValueError(f"No {color} object with valid depth")
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    v, u = np.nonzero(components == sizes.argmax())
    if len(u) < 20:
        raise ValueError("Insufficient valid object pixels")
    z = depth[v, u]
    points = np.column_stack(((u - k[0, 2]) * z / k[0, 0],
                              (v - k[1, 2]) * z / k[1, 1], z))
    world_points = points @ transform[:3, :3].T + transform[:3, 3]
    # Top-face samples avoid bias from the visible front/side faces.
    top = world_points[world_points[:, 2] > table_z + cube_size * .82]
    if len(top) < 15:
        raise ValueError("No visible top face; check table height and camera calibration")
    xy = np.median(top[:, :2], axis=0)
    center = np.r_[xy, table_z + cube_size / 2]
    return Detection(center, len(u), (int(u.min()), int(v.min()), int(u.max()), int(v.max())))


def detect_red_cube(rgb, depth, intrinsics, world_from_optical, table_z, cube_size):
    return detect_color_cube(rgb, depth, intrinsics, world_from_optical, table_z, cube_size, "red")


def locate_snack_carton(depth, intrinsics, world_from_optical, side, size, table_height=.10):
    """Locate the top face in its pick lane using the calibrated head camera."""
    depth = np.asarray(depth).squeeze()
    v, u = np.nonzero(np.isfinite(depth) & (depth > .05) & (depth < 3.))
    z = depth[v, u]
    k = intrinsics
    optical = np.column_stack(((u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z))
    world = optical @ world_from_optical[:3, :3].T + world_from_optical[:3, 3]
    height = table_height + size[2]
    lane_y = world[:, 1] if side == "left" else -world[:, 1]
    top = world[(np.abs(world[:, 2] - height) < .005)
                & (world[:, 0] > .225) & (world[:, 0] < .445)
                & (lane_y > .155) & (lane_y < .300)]
    if len(top) < 25:
        raise ValueError(f"No visible carton top in the {side} pickup lane")
    low, high = np.quantile(top[:, :2], (.02, .98), axis=0)
    if np.any(high - low < np.asarray(size[:2]) * .63):
        raise ValueError(f"Visible {side} carton is smaller than the expected footprint")
    return np.r_[(low + high) / 2, table_height + size[2] / 2]

