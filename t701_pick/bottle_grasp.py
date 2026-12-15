"""Bottle planning inputs are observations, robot calibration and known fixtures."""
import numpy as np


def basket_geometry(mixed=False):
    # Known open-top storage bin. Units in metres.
    x,y = .33,-.415
    def part(name, pos, size):
        return dict(name='bin_'+name,position=pos,size=size,static=True)
    walls=[part('base',[x,y,.104],[.292,.202,.008]),
            part('front',[x,y-.097,.138],[.292,.008,.060]),
            part('back',[x,y+.097,.138],[.292,.008,.060]),
            part('left',[x-.142,y,.138],[.008,.186,.060]),
            part('right',[x+.142,y,.138],[.008,.186,.060])]
    if mixed:
        lo,hi=-.562,-.305
        walls[0]['position'][1]=(lo+hi)/2
        walls[0]['size'][1]=hi-lo+.016
        walls[1]['position'][1]=lo-.004
        walls[2]['position'][1]=hi+.004
        for item in walls[3:]:
            item['position'][1]=(lo+hi)/2
            item['size'][1]=hi-lo
        for item in walls[1:]:
            item['position'][2]=.117
            item['size'][2]=.018
    return walls


def cloud_from_mask(cap, table_z):
    import json
    from PIL import Image
    data = np.load(cap/'observation.npz')
    results = json.loads((cap/'grounded/predictions.json').read_text())
    accepted = [r for r in results['instances'] if r['category']=='bottle']
    if len(accepted)!=1:
        raise ValueError(f'Expected one unambiguous water bottle, got {len(accepted)}')
    det = accepted[0]
    mask = np.asarray(Image.open(cap/'grounded'/det['mask']))>0
    depth = data['depth_m']
    v,u = np.nonzero(mask & np.isfinite(depth) & (depth>.05))
    k,tf = data['K'],data['world_from_optical']
    xyz = np.column_stack([u,v,np.ones(len(u))])@np.linalg.inv(k).T
    points = (xyz*depth[v,u,None])@tf[:3,:3].T+tf[:3,3]
    keep = points[:,2]>table_z+.002
    points = points[keep]
    if len(points)<500:
        raise ValueError('Too few valid depth samples in the SAM mask')
    np.save(cap/'cloud.npy',points.astype('f4'))
    rgb = data['rgb'][v[keep],u[keep]]
    with (cap/'cloud.ply').open('w') as file:
        file.write('ply\nformat ascii 1.0\nelement vertex %d\n'%len(points))
        file.write('property float x\nproperty float y\nproperty float z\n')
        file.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        np.savetxt(file,np.column_stack([points,rgb]),fmt='%.7f %.7f %.7f %d %d %d')
    return dict(detection=det,points=len(points),detection_s=results['detection_s'],
                segmentation_s=results['segmentation_s'],models=results['models'])


def measure(points, table_z):
    """Fit a horizontal cylinder tangent to the known table. Ignore ends in the fit."""
    from scipy.optimize import least_squares
    xy = points[:,:2]
    z = points[:,2]-table_z
    origin = xy.mean(0)
    eig,vec = np.linalg.eigh(np.cov(xy.T))
    if eig[1]<2*eig[0]:
        raise ValueError('Cloud has no clear long axis')
    axis = vec[:,1]*np.sign(vec[0,1] or 1.)
    a = np.arctan2(axis[1],axis[0])
    u = (xy-origin)@axis
    middle = (u>np.quantile(u,.23)) & (u<np.quantile(u,.77))
    def residual(q):
        angle, shift, r = q
        across = (xy[middle]-origin)@[-np.sin(angle),np.cos(angle)]
        return np.hypot(across-shift,z[middle]-r)-r
    guess = [a,0,np.quantile(z,.99)/2]
    fit = least_squares(residual,guess,loss='soft_l1',f_scale=.0006)
    angle,shift,r = fit.x
    if not fit.success or r<=0 or np.quantile(abs(fit.fun),.9)>.003:
        raise ValueError('Poor horizontal cylinder fit. Refusing to grasp.')
    x = np.array([np.cos(angle),np.sin(angle)])
    y = np.array([-x[1],x[0]])
    u = (xy-origin)@x
    lo,hi = np.quantile(u,[.0005,.9995])
    mid = (lo+hi)/2
    # Bias the contact centre toward the observed full-height barrel, away from the handle.
    barrel = np.quantile(u[z>1.80*r],[.005,.995]).mean()
    pose = np.eye(4)
    pose[:2,0],pose[:2,1] = x,y
    pose[:3,3] = [*(origin+x*mid+y*shift),table_z+r]
    center = pose[:3,3]+pose[:3,0]*np.clip(barrel-mid,-.023,.023)
    center[2] += .004
    diameter = 2*r
    if diameter>.065 or hi-lo<diameter*1.8:
        raise ValueError('Observed diameter or aspect ratio incompatible with gripper')
    return dict(world_from_extent=pose.tolist(),contact=center.tolist(),diameter_m=diameter,
                length_m=hi-lo,axis_deg=np.degrees(angle),
                radial_p90_mm=np.quantile(abs(fit.fun),.9)*1000,
                envelope_m=[hi-lo+.010,diameter+.002,diameter+.002])


def filter_candidates(grasps, measurement):
    pose = np.array(measurement['world_from_extent'])
    contact = np.array(measurement['contact'])
    rows = []
    for i,c in enumerate(np.array(grasps['world_from_tcp'])):
        width = float(abs(c[:3,1]@pose[:3,:3])@measurement['envelope_m'])
        delta = np.linalg.norm(c[:3,3]-contact)
        reason = None
        if not np.isfinite(c).all() or not np.isfinite(grasps['scores'][i]):
            reason = 'invalid'
        elif c[2,0]>-.985:
            reason = 'approach'
        elif width>.065:
            reason = 'opening'
        elif delta>.035:
            reason = 'recenter'
        rows.append(dict(index=i,source=grasps['candidate_source'][i],score=grasps['scores'][i],
                         width_m=width,correction_m=delta,rejected=reason))
    return sorted(rows,key=lambda r:-r['score'])


def select(arm, ready, grasps, measured, rows, basket, clearance, attempts, *, slot=None):
    from t701_pick.stack_plan import flat_object_pose,destination_tcp
    from t701_pick.bottle_ik import vertical,margin
    pose = np.asarray(measured['world_from_extent'])
    bin_center = basket[0]['position']
    floor = bin_center[2]+basket[0]['size'][2]/2
    tried = set()
    for row in rows:
        if row['rejected']:
            continue
        tcp = np.array(grasps['world_from_tcp'][row['index']])
        tcp[:3,3] = measured['contact']
        for high in (False,True):
            for symmetry in sorted((1,-1),key=lambda s:(1 if high else -1)*s*tcp[1,1]):
                grasp = tcp.copy()
                grasp[:3,1:3] *= symmetry
                key=(high,*grasp[:3,:3].round(5).ravel())
                if key in tried:
                    continue
                tried.add(key)
                stage='pickup'
                try:
                    pick=vertical(arm,grasp,clearance,high,ready)
                    stage='placement'
                    xy = slot if slot is not None else np.array(bin_center[:2])+([-.020,.020] if high else [0.,0.])
                    target = flat_object_pose(pose,xy,floor+measured['diameter_m']/2+.013)
                    drop = destination_tcp(grasp,pose,target)
                    if (drop[1,1]<0)!=high:
                        target[:3,:2]*=-1
                        drop = destination_tcp(grasp,pose,target)
                    try:
                        lower=vertical(arm,drop,clearance,high,pick[-1])
                    except ValueError:
                        # If the handle points the other way, the barrel contact is
                        # farther from the shoulder. Keep the full footprint inside.
                        if slot is not None:
                            raise
                        if high:
                            target[2,3]+=.026
                        else:
                            target[0,3]-=.025
                        drop=destination_tcp(grasp,pose,target)
                        lower=vertical(arm,drop,clearance,high,pick[-1])
                    chosen = dict(**row,symmetry=symmetry,ik_seed='elbow_circle',
                                  elbow='upper' if high else 'lower',tcp=grasp.tolist(),
                                  min_joint_margin_rad=float(margin(arm,np.vstack([pick,lower])).min()),
                                  drop_tcp=drop.tolist(),target=target.tolist())
                    return chosen,pick,lower
                except (RuntimeError,ValueError) as err:
                    attempts.append(dict(index=row['index'],high=high,flip=symmetry,stage=stage,error=str(err)))
    raise RuntimeError('No scored grasp passed continuous grasp and placement IK')
