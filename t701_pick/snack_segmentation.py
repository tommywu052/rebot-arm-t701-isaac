"""Controlled packaging segmentation from RGB + calibrated depth, never USD IDs.

Blue/yellow packaging cues are an explicit prototype classifier, not a general
semantic detector. Object locations and yaw are measured from camera input.
"""
import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, label


def segment_snacks(rgb, depth, k, world_from_optical, table_z=.10, *, workspace=None):
    rgb = np.asarray(rgb)[..., :3].astype(float)
    depth = np.asarray(depth).squeeze()
    if rgb.shape[:2] != depth.shape or depth.ndim != 2:
        raise ValueError('Aligned RGB and depth required')
    v, u = np.indices(depth.shape)
    z = np.where(np.isfinite(depth), depth, 0.)
    optical = np.stack(((u-k[0, 2])*z/k[0, 0], (v-k[1, 2])*z/k[1, 1], z), axis=-1)
    world = optical @ world_from_optical[:3, :3].T + world_from_optical[:3, 3]
    limits = workspace or {'x': (.23,.43), 'abs_y': (.12,.32), 'height': (.015,.055)}
    foreground = ((z > .05) & (world[..., 2] > table_z+limits['height'][0]) & (world[..., 2] < table_z+limits['height'][1])
                  & (world[..., 0] > limits['x'][0]) & (world[..., 0] < limits['x'][1])
                  & (np.abs(world[..., 1]) > limits['abs_y'][0]) & (np.abs(world[..., 1]) < limits['abs_y'][1]))
    components, count = label(binary_closing(foreground, iterations=1))
    result = {}
    for idx in range(1, count+1):
        mask = binary_fill_holes(components == idx)
        if np.count_nonzero(mask) < 25:
            continue
        colors = rgb[mask]
        measured_points = world[mask & foreground]
        if len(measured_points) < 25 or np.median(measured_points[:, 2]) < table_z+.021:
            continue
        footprint = np.ptp(measured_points[:, :2], axis=0)
        if np.min(footprint) < .020 or np.max(footprint) > .130:
            continue
        r, g, b = colors.T
        blue = float(np.mean((b > r*1.2) & (b > g*1.12) & (b > 45)))
        yellow = float(np.mean((r > b*1.5) & (g > b*1.25) & (r > 90)))
        # Cookie cardboard can be tan; its blue printed panel is distinctive.
        name, score = ('oreo', blue) if blue >= .04 else ('chips', yellow)
        if score < .025:
            continue
        if name in result:
            raise ValueError('Ambiguous packaging components: ' + name)
        result[name] = {'mask': mask, 'score': score, 'pixels': int(mask.sum()),
                        'points_world': world[mask & foreground]}
    if set(result) != {'oreo', 'chips'}:
        raise ValueError('Both packaging classes must be visible: ' + str(list(result)))
    return result
