"""Fit and audit denser CAD coverage for native world collision, opt-in only."""
from pathlib import Path
import json,hashlib,xml.etree.ElementTree as ET,argparse
import numpy as np
import trimesh
import cumotion as c
c.set_log_level(c.LogLevel.ERROR)
ROOT=Path(__file__).resolve().parents[1];folder=ROOT/'outputs/assets/cumotion'
parser=argparse.ArgumentParser();parser.add_argument('--links',nargs='+');parser.add_argument('--output',type=Path);parser.add_argument('--pitch',type=float,default=.003)
args=parser.parse_args();destination=args.output or folder/'world_grippers_dense.json'
if destination.exists():raise FileExistsError(destination)
robot=ET.parse(folder/'t701.urdf').getroot();result={'spheres':{},'coverage':{},'seed':701}
for link in robot.findall('link'):
    name=link.get('name')
    if (name not in args.links) if args.links else ('_gripper' not in name):continue
    collision=link.find('collision')
    if collision is None:continue
    path=Path(collision.find('geometry/mesh').get('filename'));mesh=trimesh.load_mesh(path,process=True)
    np.random.seed(701);samples=np.concatenate([mesh.vertices,mesh.sample(20000)])
    pitch=args.pitch
    centers=mesh.voxelized(pitch).points
    radii=np.full(len(centers),np.sqrt(3)*pitch/2)
    errors=[]
    for start in range(0,len(samples),512):
        errors.append(np.min(np.linalg.norm(samples[start:start+512,None]-centers,axis=-1)-radii,axis=1))
    maximum=float(np.max(np.concatenate(errors)));padding=max(0.,maximum)+.00025
    print(name,len(centers),'surface gap',maximum,'padding',padding,flush=True)
    origin=collision.find('origin');xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
    rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
    rotation=trimesh.transformations.euler_matrix(*rpy)[:3,:3]
    result['spheres'][name]=[{'center':(rotation@center+xyz).tolist(),'radius':float(radius+padding)} for center,radius in zip(centers,radii)]
    result['coverage'][name]={'count':len(centers),'surface_samples':len(samples),'maximum_unpadded_gap_m':maximum,'voxel_pitch_m':pitch,
        'radius_padding_m':padding,'mesh_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
destination.write_text(json.dumps(result,indent=2));print(destination)
