"""Bounded T701 elbow-circle seeds. All final IK and FK are vendor SDK calls."""
import numpy as np
from functools import lru_cache
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot


@lru_cache(None)
def geometry(side):
    from t701_pick.kinematics import Arm
    model=Arm(Path(__file__).resolve().parents[1]/'outputs/assets/T701_sim.urdf',side=side[0])
    offsets=np.array([t[:3,3] for t in model.origins])
    if (not np.allclose(model.axes,np.eye(3)[[1,0,2,1,2,0,1]]) or
            any(not np.allclose(t[:3,:3],np.eye(3)) for t in model.origins)):
        raise ValueError('T701 arm geometry changed')
    return offsets[:2].sum(0),-offsets[2:4,2].sum(),-offsets[4:6,2].sum()


def elbow_seeds(arm,position,rotation,n=360):
    # Ignore the 0.75 mm upper-arm lateral offset only in the initial guess.
    shoulder,u,v=geometry(arm.side)
    w=position-rotation@arm.tcp_offset-shoulder
    d=np.linalg.norm(w)
    if not abs(u-v)<d<u+v:
        return np.empty((0,7))
    direction=w/d
    h=(d*d+u*u-v*v)/(2*d)
    b=np.cross(direction,np.eye(3)[np.argmin(abs(direction))])
    b/=np.linalg.norm(b)
    t=np.arange(n)*2*np.pi/n
    e=direction*h+np.sqrt(u*u-h*h)*(np.cos(t[:,None])*b+np.sin(t[:,None])*np.cross(direction,b))
    a1=np.arctan2(-e[:,0],-e[:,2])
    a2=np.arcsin(np.clip(e[:,1]/u,-1,1))
    a1=np.r_[a1,a1+np.pi]
    a2=np.r_[a2,np.pi-a2]
    e=np.vstack([e,e])
    upper=Rot.from_euler('YX',np.c_[a1,a2])
    f=upper.inv().apply((w-e)/v)
    a3=np.arctan2(f[:,1],f[:,0])
    a4=-np.arccos(np.clip(-f[:,2],-1,1))
    candidates=[]
    for sign in (1,-1):
        j3=a3+(np.pi if sign<0 else 0)
        j4=a4*sign
        wrist=(upper*Rot.from_euler('ZY',np.c_[j3,j4])).inv()*Rot.from_matrix(rotation)
        wrist_angles=wrist.as_euler('ZXY')
        q=np.c_[a1,a2,j3,j4,wrist_angles]
        mid=(arm.lower+arm.upper)/2
        q=(q-mid+np.pi)%(2*np.pi)-np.pi+mid
        candidates.append(q)
    return np.vstack(candidates)


def margin(arm,q):
    return np.minimum(q-arm.lower,arm.upper-q)


def continuous_seeds(arm,tcp,clearance,high,reference):
    """Search a connected elbow branch from contact to clearance, respecting all limits."""
    grid=[]
    for z in np.linspace(0,clearance,25):
        qs=elbow_seeds(arm,tcp[:3,3]+[0.,0.,z],tcp[:3,:3],720)
        mask=(margin(arm,qs).min(1)>.006)&(qs[:,3]<0)&((qs[:,0]>0)==high)
        qs=qs[mask]
        if not len(qs):
            raise ValueError(f'no bounded elbow seed at +{z*1000:.1f} mm')
        slack=margin(arm,qs).min(1)
        cost=2*np.maximum(0,.075-slack)**2
        if not grid:
            # The ready state only breaks ties among connected solutions.
            cost+=.0003*((qs-reference)**2).sum(1)
            parent=None
        else:
            from scipy.spatial import cKDTree
            prev,prior,_=grid[-1]
            pairs=cKDTree(qs).sparse_distance_matrix(cKDTree(prev),.13,output_type='coo_matrix')
            if not pairs.nnz:
                raise ValueError('no continuous joint path')
            edge=pairs.data**2+prior[pairs.col]
            best=np.full(len(qs),np.inf)
            np.minimum.at(best,pairs.row,edge)
            parent=np.full(len(qs),-1,dtype=int)
            win=edge==best[pairs.row]
            parent[pairs.row[win]]=pairs.col[win]
            good=np.isfinite(best)
            qs,parent,cost=qs[good],parent[good],cost[good]+best[good]
        grid.append((qs,cost,parent))
    idx=int(grid[-1][1].argmin())
    seeds=[]
    for qs,_,parent in reversed(grid):
        seeds.append(qs[idx])
        if parent is not None:
            idx=parent[idx]
    return np.array(seeds[::-1])


def vertical(arm,tcp,clearance,high,reference):
    seeds=continuous_seeds(arm,tcp,clearance,high,reference)
    sol=[]
    for q,z in zip(seeds,np.linspace(0,clearance,len(seeds))):
        p=tcp[:3,3]+[0.,0.,z]
        sol.append(arm.ik(p,tcp[:3,:3],q,iterations=250,qp_iterations=0))
    sol=np.array(sol)
    if np.max(abs(np.diff(sol,axis=0)))>.15:
        raise ValueError('discontinuous SDK solutions')
    return sol
