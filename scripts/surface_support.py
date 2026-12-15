"""Recover incomplete vertical TSDF components with source camera evidence."""
import numpy as np


def vertical_support(surface, observed, voxel):
    """Require a connected patch and corresponding measured 3-D side returns.

    Positions are in the common world frame, after robot and movable masks.
    A cap alone or an unrelated isolated depth return cannot create a post.
    """
    points=np.asarray(surface)
    if len(points)<8 or len(observed)<60:
        return None
    low,high=points.min(axis=0),points.max(axis=0)
    if np.any((high-low)[:2]<voxel*.9):
        return None
    nearby=np.all((observed[:,:2]>=low[:2]-1.5*voxel)&
                  (observed[:,:2]<=high[:2]+1.5*voxel),axis=1)
    samples=observed[nearby & (observed[:,2]<=high[2]+1.5*voxel)]
    if len(samples)<60:
        return None
    levels=np.floor(samples[:,2]/voxel).astype(int)
    bins,counts=np.unique(levels,return_counts=True)
    dense=bins[counts>=3]
    if len(dense)<7 or np.ptp(dense)*voxel<.035:
        return None
    if abs(np.max(samples[:,2])-high[2])>2*voxel:
        return None
    return samples[np.isin(levels,dense)]
