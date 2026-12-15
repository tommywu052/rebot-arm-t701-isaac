"""Grounded SAM adapter for the older two-carton sorting and stacking demos."""
from t701_pick.grounded import single_frame


def segment_snacks(rgb, depth, k, world_from_optical, *, folder=None):
    classes = {'oreo', 'chips'}
    observations = single_frame(rgb, depth, k, world_from_optical, folder=folder, allowed=classes)
    by_class = {row['category']: row for row in observations.values()}
    if set(by_class) != classes or len(observations) != len(classes):
        raise ValueError('Expected exactly one Oreo and one chips detection')
    return by_class
