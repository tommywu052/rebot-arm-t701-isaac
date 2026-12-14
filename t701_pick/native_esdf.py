"""Registered nvblox ESDF -> NVIDIA native cuMotion SDF obstacle."""
from pathlib import Path
import hashlib
import numpy as np

class NativeEsdf:
    def __init__(self,path):
        self.path=Path(path).resolve()
        with np.load(self.path,allow_pickle=False) as data:
            self.values=np.ascontiguousarray(data['values'],dtype=np.float32)
            self.origin=np.asarray(data['origin_world'],dtype=float)
            self.resolution=float(data['voxel_size_m'])
        if self.values.ndim!=3 or min(self.values.shape)<2 or self.origin.shape!=(3,) or self.resolution<=0 or not np.all(np.isfinite(self.values)):
            raise ValueError('Finite registered 3D ESDF grid required')
        self.metadata={'path':str(self.path),'shape':list(self.values.shape),'origin_world':self.origin.tolist(),
                       'voxel_size_m':self.resolution,'sha256':hashlib.sha256(self.values.tobytes()).hexdigest(),
                       'source':'NVIDIA nvblox GPU ESDF','native_type':'cumotion.Obstacle.Type.SDF',
                       'native_half_voxel_diagonal_padding_m':float(np.sqrt(3)*self.resolution/2)}

    def attach(self,world):
        import cumotion as c
        obstacle=c.create_obstacle(c.Obstacle.Type.SDF)
        grid=c.Obstacle.Grid(*self.values.shape,self.resolution,c.Obstacle.GridPrecision.FLOAT,c.Obstacle.GridPrecision.FLOAT)
        obstacle.set_attribute(c.Obstacle.Attribute.GRID,grid)
        handle=world.add_obstacle(obstacle,c.Pose3(c.Rotation3.from_matrix(np.eye(3)),self.origin))
        world.set_sdf_grid_values_from_host(handle,self.values)
        return handle

    def distances(self,points,*,native_padding=True):
        from scipy.ndimage import map_coordinates
        points=np.asarray(points);coords=((points-self.origin)/self.resolution).T
        result=map_coordinates(self.values,coords,order=1,mode='constant',cval=1.)
        return result-(np.sqrt(3)*self.resolution/2 if native_padding else 0.)
