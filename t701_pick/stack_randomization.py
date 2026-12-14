"""Reproducible, non-overlapping scene randomization within the tested arm zone.

This configures the simulator only. Perception and placement planning must not
read these positions or orientations as object detections.
"""
import numpy as np

BOUNDS = {'top_x': [.355,.380], 'top_y': [.205,.235],
          'bottom_x': [.285,.315], 'bottom_y': [.295,.325],
          'yaw_deg': [12.,24.], 'separation_m': .012}
HALF = np.array([.090,.0374])/2


def separated(a, angle_a, b, angle_b, margin=.012):
    def rotation(angle):
        c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
        return np.array([[c,-s],[s,c]])
    ra,rb=rotation(angle_a),rotation(angle_b);delta=np.asarray(b)-a
    for axis in np.r_[ra.T,rb.T]:
        support_a=float(np.abs(ra.T@axis)@HALF)
        support_b=float(np.abs(rb.T@axis)@HALF)
        if abs(delta@axis) >= support_a+support_b+margin:
            return True
    return False


def sample_stack_layout(seed, top):
    if top not in ('oreo','chips'):raise ValueError('Unknown top carton')
    rng=np.random.default_rng(seed)
    for draws in range(1,1001):
        t=[float(rng.uniform(*BOUNDS[k])) for k in ('top_x','top_y')]
        b=[float(rng.uniform(*BOUNDS[k])) for k in ('bottom_x','bottom_y')]
        yaw=rng.uniform(*BOUNDS['yaw_deg'],size=2).tolist()  # Oreo, chips
        ti=0 if top=='oreo' else 1
        if separated(t,yaw[ti],b,yaw[1-ti],BOUNDS['separation_m']):
            return {'randomized':True,'seed':int(seed),'top_object':top,
                    'bottom_object':'chips' if top=='oreo' else 'oreo',
                    'top_xy':t,'bottom_xy':b,'yaw_degrees':yaw,
                    'bounds':BOUNDS,'draw_count':draws,'used_for':'scene initialization only'}
    raise ValueError('No non-overlapping layout sampled within the declared bounds')
