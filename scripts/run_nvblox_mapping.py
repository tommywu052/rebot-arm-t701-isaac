"""Real NVIDIA nvblox GPU TSDF/ESDF from calibrated camera observations.

Inputs contain RGB-D, measured robot joints / URDF self geometry, and estimated
movable-object poses. Scene obstacle spawn poses are deliberately not inputs.
Run in the isolated WSL nvblox environment, not the model inference environment.
"""
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np
import torch
from scipy.ndimage import label,binary_dilation
from PIL import Image
from nvblox_torch.mapper import Mapper,QueryType
from nvblox_torch.mapper_params import MapperParams,ProjectiveIntegratorParams
from nvblox_torch.sensor import Sensor
from nvblox_torch.constants import constants
import nvblox_torch

import sys
from types import SimpleNamespace


def integrate(a, mapper=None, *, mode='initial'):
    # Keep one CUDA mapper live across frames. At a parked scan, start a
    # fresh fusion window to evict moving-arm traces and obsolete surfaces.
    live = mode == 'motion'
    a.output.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    report={'status':'running','backend':'NVIDIA nvblox CUDA TSDF / ESDF','nvblox_version':nvblox_torch.__version__,
            'torch_version':torch.__version__,'voxel_size_m':a.voxel_size,'obstacle_poses_from_usd':False,
            'robot_self_filter':'URDF CAD bounding boxes at measured joint configuration, 6mm padding',
            'known_movable_filter':'FoundationPose oriented boxes, 8mm padding',
            'known_support_filter_padding_m':.008,'views':[]}
    def save():(a.output/'report.json').write_text(json.dumps(report,indent=2))
    save()
    obs=np.load(a.capture/'observation.npz');geometry=json.loads((a.capture/'robot_geometry.json').read_text())
    poses=json.loads(a.poses.read_text())['objects']
    known=[]
    for name,row in poses.items():
        pose=obs['world_from_optical']@np.asarray(row['optical_from_object'])
        known.append({'name':name,'center':pose[:3,3].tolist(),'rotation':pose[:3,:3].tolist(),
                      'size':(np.asarray(row['size_m'])+.016).tolist()})
    support_file=a.known_support or a.capture/'known_support_geometry.json'
    supports=json.loads(support_file.read_text()) if support_file.exists() else []
    for item in supports:
        known.append({'name':item['name'],'center':item['position'],'rotation':np.eye(3).tolist(),
                      'size':(np.asarray(item['size'])+.016).tolist()})
    report['calibrated_support_parts_filtered']=len(supports)
    native=np.asarray(obs['depth_m']).squeeze()
    views=[]
    if mode=='initial':
        stereo=np.load(a.capture/'selected_depth.npy')
        stereo=np.where(np.isfinite(stereo)&(np.abs(stereo-native)<.008),stereo,0.)
        views.append(('head_stereo',stereo,obs['K'],obs['world_from_optical']))
    views.append(('head_rgbd',native,obs['K'],obs['world_from_optical']))
    for side in (() if live else ('left','right')):
        calibration=geometry['wrists'][side]
        views.append((side+'_d405',np.load(a.capture/(side+'_d405_depth_m.npy')),
                      np.asarray(calibration['K']),np.asarray(calibration['world_from_optical'])))
    projective=ProjectiveIntegratorParams()
    projective.projective_integrator_truncation_distance_vox=16.
    parameters=MapperParams();parameters.set_projective_integrator_params(projective)
    report['tsdf_truncation_distance_vox']=16.
    if mapper is None or not live or getattr(a, "renew", False):
        mapper=Mapper(voxel_sizes_m=[a.voxel_size],mapper_parameters=parameters)
    repeats=1 if live else 4
    torch.cuda.synchronize()
    mapping_started=time.monotonic()
    head_points=np.empty((0,3))
    for name,depth,k,optical in views:
        depth=np.asarray(depth,dtype=np.float32).squeeze()
        v,u=np.nonzero(np.isfinite(depth)&(depth>.03)&(depth<2.))
        z=depth[v,u]
        xyz=np.column_stack(((u-k[0,2])*z/k[0,0],(v-k[1,2])*z/k[1,1],z))
        world=xyz@optical[:3,:3].T+optical[:3,3]
        valid=(world[:,0]>.08)&(world[:,0]<.53)&(np.abs(world[:,1])<.54)&(world[:,2]>.09)&(world[:,2]<.42)
        if live:
            # During motion, ignore low movable cartons, cubes, and supports.
            # Parked scans use the complete scene, including free-space rays.
            valid &= world[:,2]>.15
        indices=np.flatnonzero(valid)
        world=world[indices]
        keep=np.ones(len(world),bool)
        for box in geometry['robot_boxes']+known:
            center=np.asarray(box['center']);rotation=np.asarray(box['rotation']);half=np.asarray(box['size'])/2
            extent=np.abs(rotation)@half
            possible=keep & (np.abs(world[:,0]-center[0])<=extent[0])
            if not possible.any():continue
            possible&=(np.abs(world[:,1]-center[1])<=extent[1])&(np.abs(world[:,2]-center[2])<=extent[2])
            if not possible.any():continue
            local=(world[possible]-center)@rotation
            keep[np.flatnonzero(possible)[np.all(np.abs(local)<=half,axis=-1)]]=False
        if name=='head_rgbd':
            head_points=world[keep & (world[:,2]>.15)]
        retained=np.zeros(depth.shape,bool)
        retained[v[indices[keep]],u[indices[keep]]]=True
        # Table and tray observations also allocate measured free-space rays,
        # allowing ESDF propagation throughout the visible workspace.
        clean=np.where(retained,depth,0.).astype(np.float32)
        if not live:np.save(a.output/(name+'_filtered_depth.npy'),clean)
        if not live:Image.fromarray((retained*255).astype(np.uint8)).save(a.output/(name+'_map_mask.png'))
        report['views'].append({'name':name,'valid_obstacle_pixels':int(retained.sum()),
            'world_from_optical':optical.tolist(),'K':k.tolist(),'source':'stereo with RGB-D agreement gate' if name=='head_stereo' else 'native RGB-D'})
        save()
        if not retained.any():continue
        sensor=Sensor.from_camera(fu=float(k[0,0]),fv=float(k[1,1]),cu=float(k[0,2]),cv=float(k[1,2]),
                                  width=depth.shape[1],height=depth.shape[0])
        image=torch.as_tensor(clean,device='cuda',dtype=torch.float32)
        pose=torch.as_tensor(optical,dtype=torch.float32,device='cpu')
        for _ in range(repeats):mapper.add_depth_frame(image,pose,sensor)
    mapper.update_esdf();torch.cuda.synchronize()
    report['integration_and_esdf_s']=time.monotonic()-mapping_started
    origin=np.array([.08,-.53,.085],dtype=np.float32);maximum=np.array([.52,.53,.50],dtype=np.float32)
    shape=np.ceil((maximum-origin)/a.voxel_size).astype(int)+1
    coords=np.stack(np.meshgrid(*(origin[i]+np.arange(shape[i])*a.voxel_size for i in range(3)),indexing='ij'),axis=-1).astype(np.float32)
    query=torch.as_tensor(coords.reshape(-1,3),device='cuda',dtype=torch.float32)
    query_spheres=torch.cat([query,torch.zeros((len(query),1),device='cuda')],dim=1)
    esdf=mapper.query_layer(QueryType.ESDF,query_spheres).reshape(tuple(shape)).cpu().numpy()
    tsdf=mapper.query_layer(QueryType.TSDF,query).reshape((*shape,2)).cpu().numpy()
    unknown=float(constants.esdf_unknown_distance());observed=np.isfinite(esdf)&~np.isclose(esdf,unknown)
    values=np.where(observed,esdf,1.).astype(np.float32)
    surface=(tsdf[...,1]>.1)&(np.abs(tsdf[...,0])<a.voxel_size*1.5)&(coords[...,2]>.155)
    # On slim vertical posts the measured front can have gaps in Z. Group
    # connected XY footprints, retaining only real TSDF samples for extents.
    footprint=surface.any(axis=2)
    components,count=label(binary_dilation(footprint,iterations=1))
    obstacles=[]
    unmodeled=[]
    for idx in range(1,count+1):
        points=coords[(components==idx)[:,:,None]&surface]
        if not len(points):continue
        low,high=points.min(axis=0),points.max(axis=0)
        voxels=len(points)
        support=0
        if voxels<20 or high[2]-low[2]<.035:
            # A tall thin post can have a reconstructed cap with missing
            # sides. Require a vertical column of independent depth samples
            # under that measured cap, rather than dropping the component.
            from surface_support import vertical_support
            column=vertical_support(points,head_points,a.voxel_size)
            if column is None:
                if voxels>=8:
                    unmodeled.append(dict(voxels=voxels,low=low.tolist(),high=high.tolist()))
                continue
            support=len(column)
            low=np.minimum(low,column.min(axis=0))
            high=np.maximum(high,column.max(axis=0))
        # Calibrated tabletop support closes the unobserved final centimeter.
        low[:2]-=.0075;high+=.0075;low[2]=.10
        obstacles.append({'name':f'nvblox_obstacle_{len(obstacles)+1}','position':((low+high)/2).tolist(),
            'size':(high-low).tolist(),'static':True,'native_exclude':False,'source':'nvblox TSDF + measured depth column' if support else 'nvblox TSDF surface envelope',
            'observed_surface_voxels':voxels,'supporting_depth_pixels':support})
    writer=np.savez if live else np.savez_compressed
    writer(a.output/'esdf.npz',values=values,observed=observed,origin_world=origin,voxel_size_m=a.voxel_size)
    points=coords[surface];np.save(a.output/'surface_points.npy',points)
    (a.output/'mesh_guard_obstacles.json').write_text(json.dumps(obstacles,indent=2))
    report.update(status='mapped',grid_shape=shape.tolist(),grid_origin_world=origin.tolist(),
        observed_voxels=int(observed.sum()),negative_esdf_voxels=int(np.sum(observed&(esdf<0))),
        surface_voxels=int(surface.sum()),mapped_obstacles=obstacles,
        unmodeled_surfaces=unmodeled,mode=mode,unique_optical_views=1 if live else 3,depth_sources=len(views),integrations_per_source=repeats,
        planning_geometry='native ESDF plus conservative nvblox-derived surface envelopes for observed obstacles',
        unknown_distance_sentinel=unknown,
        unknown_policy='unobserved grid cells +1m; mapped surfaces only, no claim of unknown-space coverage',
        esdf_sha256=hashlib.sha256(values.tobytes()).hexdigest(),elapsed_s=time.monotonic()-started)
    if not live and not report['negative_esdf_voxels']:
        raise RuntimeError('Empty signed ESDF: '+str((len(obstacles),report['negative_esdf_voxels'])))
    if mode!='initial':
        save()
        return mapper
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    index=int(round((.18-origin[2])/a.voxel_size))
    fig,ax=plt.subplots(figsize=(10,6),facecolor='#11161c');ax.set_facecolor('#11161c')
    image=ax.imshow(np.ma.masked_where(~observed[:,:,index],values[:,:,index]),origin='lower',
        extent=[origin[1],origin[1]+(shape[1]-1)*a.voxel_size,origin[0],origin[0]+(shape[0]-1)*a.voxel_size],
        vmin=-.02,vmax=.12,cmap='RdYlGn',aspect='equal')
    ax.set_title('NVBLOX GPU ESDF  |  Z = 0.18 m',color='white');ax.set_xlabel('World Y (m)',color='white');ax.set_ylabel('World X (m)',color='white');ax.tick_params(colors='white');ax.invert_xaxis()
    bar=fig.colorbar(image,ax=ax);bar.set_label('Signed distance (m)',color='white');bar.ax.tick_params(colors='white')
    fig.tight_layout();fig.savefig(a.output/'esdf_slice.png',dpi=150,facecolor=fig.get_facecolor());plt.close(fig)
    save()
    return mapper


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--capture',type=Path)
    p.add_argument('--poses',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--voxel-size',type=float,default=.005)
    p.add_argument('--known-support',type=Path)
    p.add_argument('--stream',action='store_true')
    a=p.parse_args()
    if not a.stream:
        if not (a.capture and a.poses and a.output):p.error('Supply capture, poses and output directories')
        try:
            integrate(a)
        except BaseException as error:
            path=a.output/'report.json'
            if path.exists():
                report=json.loads(path.read_text())
                report.update(status='failed',error=str(error))
                path.write_text(json.dumps(report,indent=2))
            raise
        return
    mapper=None
    for line in sys.stdin:
        job=json.loads(line)
        folder=Path(job['folder'])
        params=SimpleNamespace(capture=folder,poses=folder/'poses.json',output=folder,
                               voxel_size=a.voxel_size,known_support=None,renew=job['renew'])
        mapper=integrate(params,mapper,mode=job['mode'])
        print('READY',flush=True)


if __name__=='__main__':
    main()
