"""Post-execution physics evaluation; never imported by the perception models."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from t701_pick.stack_plan import SIZE

def polygon_area(p):
    return abs(float(np.dot(p[:,0],np.roll(p[:,1],1))-np.dot(p[:,1],np.roll(p[:,0],1))))/2 if len(p)>=3 else 0.

def intersection(subject,clip):
    result=list(subject)
    def cross(a,b):return a[0]*b[1]-a[1]*b[0]
    for i in range(len(clip)):
        a,b=clip[i-1],clip[i];points=result;result=[]
        if not len(points):break
        prev=points[-1]
        for cur in points:
            dc,dp=cross(b-a,cur-a),cross(b-a,prev-a)
            if (dc>=-1e-12)!=(dp>=-1e-12):
                result.append(prev+(cur-prev)*dp/(dp-dc))
            if dc>=-1e-12:result.append(cur)
            prev=cur
    return np.asarray(result)

def corners(pose):
    signs=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    return signs*(SIZE/2) @ pose[:3,:3].T+pose[:3,3]

def evaluate_stack(bottom,top,history,initial_bottom,*,table_z=.10,lifted=False):
    bc,tc=corners(bottom),corners(top)
    bp=bc[ConvexHull(bc[:,:2]).vertices,:2];tp=tc[ConvexHull(tc[:,:2]).vertices,:2]
    fraction=polygon_area(intersection(tp,bp))/polygon_area(tp)
    drift={name:float(np.max(np.linalg.norm(np.asarray(history[name])-history[name][-1],axis=1))) for name in ('bottom','top')}
    gap=float(tc[:,2].min()-bc[:,2].max())
    xy=float(np.linalg.norm(top[:2,3]-bottom[:2,3]))
    tilt={name:float(np.rad2deg(np.arccos(np.clip(abs(p[2,2]),0,1)))) for name,p in [('bottom',bottom),('top',top)]}
    yaw=[np.arctan2(p[1,0],p[0,0]) for p in (bottom,top)]
    yaw_error=float(np.rad2deg(abs((yaw[1]-yaw[0]+np.pi/2)%np.pi-np.pi/2)))
    bottom_shift=float(np.linalg.norm(bottom[:2,3]-initial_bottom[:2]))
    checks={'physical_lift':bool(lifted),'center_aligned':xy<.005,'supported_footprint':fraction>=.85,
            'support_contact':-.001<=gap<=.002,'bottom_on_table':abs(float(bc[:,2].min())-table_z)<.002,
            'upright':max(tilt.values())<5.,'yaw_aligned':yaw_error<5.,
            'stable_3s':max(drift.values())<.002,'bottom_not_displaced':bottom_shift<.005}
    return {'passed':all(checks.values()),'checks':checks,'xy_error_m':xy,'support_gap_m':gap,
            'overlap_fraction':fraction,'tilt_deg':tilt,'yaw_error_deg':yaw_error,
            'max_position_drift_m':drift,'bottom_shift_m':bottom_shift,
            'bottom_world_pose':bottom.tolist(),'top_world_pose':top.tolist()}
