"""Deterministic task-independent tabletop boxes, shared by both planners."""
import numpy as np
from t701_pick.dual_plan import placements


def tabletop_obstacles(seed, count=3):
    if not 0 <= count <= 8:
        raise ValueError('Use zero to eight tabletop obstacles')
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 701, 20]))
    protected = list(placements(seed).values()) + [[.30,.34,.1175],[.30,-.34,.1175]]
    result=[]
    for attempt in range(2000):
        if len(result)==count:
            return result
        size=np.array([rng.uniform(.035,.065),rng.uniform(.035,.065),rng.uniform(.04,.09)])
        position=np.array([rng.uniform(.21,.50),rng.uniform(-.43,.43),.10+size[2]/2])
        # Reserve grasp/drop access, not the robot's swept volume. A blocked
        # arm corridor is a genuine failed trial and is never resampled.
        if any(np.all(np.abs(position[:2]-np.array(p[:2])) < size[:2]/2+.075) for p in protected):
            continue
        if any(np.all(np.abs(position[:2]-np.array(o['position'][:2])) < (size[:2]+np.array(o['size'][:2]))/2+.025) for o in result):
            continue
        result.append({'name':f'obstacle_{len(result):02d}', 'position':position.tolist(),
                       'size':size.tolist(),'allow_gripper':None,'held_by':None,'kind':'static_obstacle'})
    raise RuntimeError('Unable to sample nonoverlapping scene')
