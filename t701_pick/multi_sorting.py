"""Multi-instance RGB/depth segmentation and category-specific tray geometry.

Known packages and controlled cube colors, not an open-vocabulary detector.
No actor poses, segmentation IDs or spawn locations enter this module.
"""
import numpy as np
from scipy.ndimage import label,binary_erosion,binary_dilation,binary_fill_holes
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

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

def segment_instances(rgb,depth,k,optical,*,table_z=.1):
    rgb=np.asarray(rgb)[...,:3].astype(float);depth=np.asarray(depth).squeeze()
    v,u=np.indices(depth.shape);z=np.where(np.isfinite(depth),depth,0.)
    points=np.stack(((u-k[0,2])*z/k[0,0],(v-k[1,2])*z/k[1,1],z),axis=-1)
    world=points@optical[:3,:3].T+optical[:3,3]
    fg=(z>.05)&(world[...,2]>table_z+.019)&(world[...,2]<table_z+.075)&(world[...,0]>.10)&(world[...,0]<.55)&(np.abs(world[...,1])<.49)
    # Neighboring image silhouettes can touch while their surfaces lie several
    # centimeters apart. Connect pixels by measured 3-D continuity, not 2-D fill.
    ids=np.full(depth.shape,-1,dtype=np.int32);ids[fg]=np.arange(fg.sum())
    first=[];second=[]
    for axis in (0,1):
        a=(slice(None,-1),slice(None)) if axis==0 else (slice(None),slice(None,-1))
        b=(slice(1,None),slice(None)) if axis==0 else (slice(None),slice(1,None))
        valid=fg[a]&fg[b]&(np.linalg.norm(world[a]-world[b],axis=-1)<.003)
        first.append(ids[a][valid]);second.append(ids[b][valid])
    aa=np.concatenate(first);bb=np.concatenate(second)
    count,groups=connected_components(coo_matrix((np.ones(len(aa)),(aa,bb)),shape=(int(fg.sum()),)*2),directed=False)
    components=np.zeros(depth.shape,dtype=np.int32);components[fg]=groups+1
    rows=[]
    for idx in range(1,count+1):
        mask=components==idx
        if mask.sum()<120:continue
        xyz=world[mask];extent=np.ptp(xyz[:,:2],axis=0)
        if min(extent)<.016 or max(extent)>.14:continue
        centered=xyz[:,:2]-np.mean(xyz[:,:2],axis=0)
        _,_,axes=np.linalg.svd(centered,full_matrices=False)
        lengths=np.ptp(centered@axes.T,axis=0)
        colors=rgb[mask];r,g,b=colors.T
        if max(lengths)>.064:
            blue=np.mean((b>1.2*r)&(b>1.12*g)&(b>45))
            category='oreo' if blue>.04 else 'chips';size=CARTON
        else:
            rr,gg,bb=np.median(colors,axis=0)
            if rr>1.4*bb and gg>1.4*bb and min(rr,gg)>.50*max(rr,gg):category='yellow'
            elif gg>1.18*max(rr,bb):category='green'
            elif bb>1.18*max(rr,gg):category='blue'
            elif rr>1.18*max(gg,bb):category='red'
            else:continue
            size=(.035,)*3
        rows.append({'category':category,'mask':mask,'size_m':list(size),
                     'center_measured':np.median(xyz,axis=0),'pixels':int(mask.sum())})
    result={};counts={}
    for row in sorted(rows,key=lambda r:(r['category'],abs(r['center_measured'][1]),r['center_measured'][0])):
        category=row['category'];counts[category]=counts.get(category,0)+1
        result[f'{category}_{counts[category]:02d}']=row
    return result

def inside_tray(pose,size,tray,*,tolerance=.002):
    half=np.asarray(size)/2
    points=np.array([[x,y,z] for x in (-half[0],half[0]) for y in (-half[1],half[1]) for z in (-half[2],half[2])])
    points=points@pose[:3,:3].T+pose[:3,3]
    center=np.asarray(tray['center']);inner=np.asarray(tray['size'])/2-.004
    return bool(np.all(np.abs(points[:,:2]-center)<=inner+tolerance))
