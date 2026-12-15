"""Tray geometry and multi-instance RGB inference for T701 sorting."""
import numpy as np
from t701_pick.grounded import single_frame

CARTON=(.09,.0374,.032)
COLORS={'oreo':(.30,.15,.65),'chips':(.95,.35,.04),
        'yellow':(.95,.80,.025),'green':(.04,.72,.12),
        'red':(.90,.025,.025),'blue':(.025,.10,.90)}

def tray_layout():
    result={}
    for category,sign in [('oreo',1),('chips',-1)]:
        result[category]={'center':[.17,sign*.373],'size':[.175,.241],
            'slots':[[.145,sign*.3087],[.17,sign*.373],[.185,sign*.4433]],
            'yaw':np.deg2rad(-30*sign)}
    for category,sign in [('yellow',1),('green',-1)]:
        result[category]={'center':[.205,sign*.1875],'size':[.095,.120],
                         'slots':[[.205,sign*.1575],[.205,sign*.2175]],'yaw':0.}
    return result

def segment_instances(rgb, depth, k, optical, *, folder=None):
    """One-shot interface. The live runner reuses a GroundedCamera across frames."""
    return single_frame(rgb, depth, k, optical, folder=folder)


def inside_tray(pose,size,tray,*,tolerance=.002):
    half=np.asarray(size)/2
    points=np.array([[x,y,z] for x in (-half[0],half[0]) for y in (-half[1],half[1]) for z in (-half[2],half[2])])
    points=points@pose[:3,:3].T+pose[:3,3]
    center=np.asarray(tray['center']);inner=np.asarray(tray['size'])/2-.004
    return bool(np.all(np.abs(points[:,:2]-center)<=inner+tolerance))
