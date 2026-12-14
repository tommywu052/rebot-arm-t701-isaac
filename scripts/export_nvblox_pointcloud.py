"""Export measured RGB-D and actual nvblox ESDF as 3D review artifacts."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go

p=argparse.ArgumentParser();p.add_argument('--map',type=Path,required=True);p.add_argument('--capture',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
data=np.load(a.map/'esdf.npz');values=data['values'];valid=data['observed'];origin=data['origin_world'];resolution=float(data['voxel_size_m'])
indices=np.indices(values.shape).reshape(3,-1).T;xyz=origin+indices*resolution;distance=values.ravel();known=valid.ravel()
region=(xyz[:,0]>.20)&(xyz[:,0]<.38)&(np.abs(xyz[:,1])>.25)&(np.abs(xyz[:,1])<.46)&(xyz[:,2]>.13)&(xyz[:,2]<.31)
mask=known&region&(distance<.05)&(distance>-.02)
field=xyz[mask];d=distance[mask]
take=np.linspace(0,len(field)-1,min(len(field),18000),dtype=int);field=field[take];d=d[take]
colors=(plt.colormaps['RdYlGn'](np.clip((d+.01)/.06,0,1))[:,:3]*255).astype(np.uint8)
workspace_mask=known&(distance>-.025)&(distance<.15)
workspace=xyz[workspace_mask];workspace_d=distance[workspace_mask]
take=np.linspace(0,len(workspace)-1,min(len(workspace),40000),dtype=int)
workspace=workspace[take];workspace_d=workspace_d[take]
workspace_colors=(plt.colormaps['RdYlGn'](np.clip((workspace_d+.025)/.175,0,1))[:,:3]*255).astype(np.uint8)
surface=np.load(a.map/'surface_points.npy')
from PIL import Image
obs=np.load(a.capture/'observation.npz');calibration=json.loads((a.capture/'robot_geometry.json').read_text())
views=[(obs['rgb'],obs['depth_m'],obs['K'],obs['world_from_optical'])]
for side in ('left','right'):
    c=calibration['wrists'][side]
    views.append((np.asarray(Image.open(a.capture/(side+'_d405.png')))[...,:3],np.load(a.capture/(side+'_d405_depth_m.npy')),np.asarray(c['K']),np.asarray(c['world_from_optical'])))
cloud=[];rgb=[]
for image,depth,k,pose in views:
    depth=np.asarray(depth).squeeze();v,u=np.indices(depth.shape);good=np.isfinite(depth)&(depth>.03)&(depth<2)
    points=np.stack(((u-k[0,2])*depth/k[0,0],(v-k[1,2])*depth/k[1,1],depth),axis=-1)
    points=points@pose[:3,:3].T+pose[:3,3]
    good&=(points[...,0]>.10)&(points[...,0]<.53)&(np.abs(points[...,1])<.55)&(points[...,2]>.09)&(points[...,2]<.43)
    cloud.append(points[good]);rgb.append(image[good])
cloud=np.concatenate(cloud);rgb=np.concatenate(rgb)
_,unique=np.unique(np.floor(cloud/.004).astype(np.int32),axis=0,return_index=True)
unique=unique[np.linspace(0,len(unique)-1,min(len(unique),30000),dtype=int)];cloud=cloud[unique];rgb=rgb[unique]
def ply(path,points,colors,distances=None):
    with path.open('w',encoding='ascii') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n')
        if distances is not None:f.write('property float signed_distance_m\n')
        f.write('end_header\n')
        for i,(point,color) in enumerate(zip(points,colors)):
            f.write(' '.join([*(f'{v:.6f}' for v in point),*(str(int(v)) for v in color)]+([f'{distances[i]:.6f}'] if distances is not None else []))+'\n')
ply(a.output/'scene_rgbd.ply',cloud,rgb)
ply(a.output/'esdf_distance_cloud.ply',field,colors,d)
ply(a.output/'esdf_workspace_cloud.ply',workspace,workspace_colors,workspace_d)
ply(a.output/'nvblox_obstacle_surface.ply',surface,np.tile([118,185,0],(len(surface),1)))
traces=[go.Scatter3d(x=cloud[:,0],y=cloud[:,1],z=cloud[:,2],mode='markers',name='RGB-D scene',
    marker={'size':1.8,'color':['rgb(%d,%d,%d)'%tuple(c) for c in rgb]},hovertemplate='X %{x:.3f} m<br>Y %{y:.3f} m<br>Z %{z:.3f} m<extra></extra>'),
    go.Scatter3d(x=surface[:,0],y=surface[:,1],z=surface[:,2],mode='markers',name='nvblox TSDF surface',visible=False,
        marker={'size':3,'color':'#76b900'}),
    go.Scatter3d(x=field[:,0],y=field[:,1],z=field[:,2],mode='markers',name='nvblox ESDF distances',visible=False,
        marker={'size':2,'color':d*1000,'colorscale':'RdYlGn','cmin':-10,'cmax':50,'opacity':.25,'colorbar':{'title':'ESDF mm'}},
        hovertemplate='X %{x:.3f} m<br>Y %{y:.3f} m<br>Z %{z:.3f} m<br>ESDF %{marker.color:.1f} mm<extra></extra>'),
    go.Scatter3d(x=workspace[:,0],y=workspace[:,1],z=workspace[:,2],mode='markers',name='Observed ESDF workspace (sampled)',visible=False,
        marker={'size':1.7,'color':workspace_d*1000,'colorscale':'RdYlGn','cmin':-25,'cmax':150,'opacity':.12,'colorbar':{'title':'ESDF mm'}},
        hovertemplate='X %{x:.3f} m<br>Y %{y:.3f} m<br>Z %{z:.3f} m<br>ESDF %{marker.color:.1f} mm<extra></extra>')]
fig=go.Figure(traces)
axis={'backgroundcolor':'#11161c','gridcolor':'#36414b','zerolinecolor':'#36414b','color':'#ddd'}
fig.update_layout(title='T701 模擬相機 3D 場景 / nvblox ESDF（5 mm 體素）',template='plotly_dark',paper_bgcolor='#11161c',
    margin={'l':0,'r':0,'t':100,'b':0},height=780,
    scene={'xaxis':{**axis,'title':'World X (m)'},'yaxis':{**axis,'title':'World Y (m)'},'zaxis':{**axis,'title':'World Z (m)'},
           'aspectmode':'data','camera':{'eye':{'x':1.6,'y':-1.2,'z':1.4}}},
    updatemenus=[{'type':'buttons','direction':'right','x':0,'y':1.08,'buttons':[
        {'label':'RGB-D 桌面點雲','method':'update','args':[{'visible':[True,False,False,False]}]},
        {'label':'nvblox 障礙物表面','method':'update','args':[{'visible':[False,True,False,False]}]},
        {'label':'ESDF 障礙柱附近','method':'update','args':[{'visible':[False,True,True,False]}]},
        {'label':'ESDF 工作區抽樣','method':'update','args':[{'visible':[False,True,False,True]}]}]}])
fig.write_html(a.output/'T701_nvblox_3d.html',include_plotlyjs=True,full_html=True)
fig=plt.figure(figsize=(16,7),facecolor='#11161c')
for i,title in enumerate(['Simulated RGB-D scene','NVBLOX GPU ESDF / obstacle ROI'],1):
    ax=fig.add_subplot(1,2,i,projection='3d',facecolor='#11161c')
    if i==1:ax.scatter(*cloud[::2].T,c=rgb[::2]/255.,s=1,depthshade=False)
    else:
        ax.scatter(*field[::2].T,c=d[::2]*1000,cmap='RdYlGn',vmin=-10,vmax=50,s=1,alpha=.12,depthshade=False)
        ax.scatter(*surface.T,c='#76b900',s=4,depthshade=False)
    ax.set_title(title,color='white');ax.set_xlabel('X (m)',color='white');ax.set_ylabel('Y (m)',color='white');ax.set_zlabel('Z (m)',color='white')
    ax.set_xlim(.10,.53);ax.set_ylim(-.54,.54);ax.set_zlim(.09,.35);ax.set_box_aspect((.43,1.08,.26));ax.view_init(elev=34,azim=-36)
    ax.tick_params(colors='#ccc');ax.xaxis.pane.fill=False;ax.yaxis.pane.fill=False;ax.zaxis.pane.fill=False
fig.tight_layout();fig.savefig(a.output/'T701_nvblox_3d.png',dpi=150,facecolor=fig.get_facecolor());plt.close(fig)
fig=plt.figure(figsize=(8,6),facecolor='#11161c');ax=fig.add_subplot(111,projection='3d',facecolor='#11161c')
ax.scatter(*field[::3].T,c=d[::3]*1000,cmap='RdYlGn',vmin=-10,vmax=50,s=2,alpha=.17,depthshade=False)
ax.scatter(*surface.T,c='#76b900',s=6,depthshade=False)
ax.set_title('NVBLOX 3D ESDF | 5 mm voxels',color='white');ax.set_xlabel('X (m)',color='white');ax.set_ylabel('Y (m)',color='white');ax.set_zlabel('Z (m)',color='white')
ax.set_xlim(.15,.42);ax.set_ylim(-.48,.48);ax.set_zlim(.1,.32);ax.set_box_aspect((.27,.96,.22));ax.view_init(elev=35,azim=-38);ax.tick_params(colors='#ccc')
ax.xaxis.pane.fill=False;ax.yaxis.pane.fill=False;ax.zaxis.pane.fill=False
fig.tight_layout();fig.savefig(a.output/'nvblox_3d_map.png',dpi=120,facecolor=fig.get_facecolor());plt.close(fig)
(a.output/'pointcloud_report.json').write_text(json.dumps({'source_capture':str(a.capture.resolve()),'source_nvblox_map':str(a.map.resolve()),
    'rgbd_points':len(cloud),'esdf_points':len(field),'esdf_workspace_points':len(workspace),'tsdf_surface_points':len(surface),'voxel_size_m':resolution,
    'workspace_display_distance_range_m':[-.025,.15],'unknown_voxels_displayed':False,
    'obstacle_ROI_display_only':{'world_x_m':[.20,.38],'abs_world_y_m':[.25,.46],'world_z_m':[.13,.31]},
    'rgbd_contains_known_movable_objects':True,'nvblox_map_excludes_known_movable_objects_and_robot':True,
    'note':'Initial simulated-camera mapping capture; physical sorting validation is a separate result.'},indent=2))
print(json.dumps({'output':str(a.output),'rgbd_points':len(cloud),'esdf_points':len(field),'surface_points':len(surface)}))
