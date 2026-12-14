"""Confirm native cuMotion SDF grid indexing and coordinate convention."""
import cumotion as c
import numpy as np
c.set_log_level(c.LogLevel.ERROR)
world=c.create_world();view=world.add_world_view()
obstacle=c.create_obstacle(c.Obstacle.Type.SDF)
grid=c.Obstacle.Grid(9,9,9,.01,c.Obstacle.GridPrecision.FLOAT,c.Obstacle.GridPrecision.FLOAT)
obstacle.set_attribute(c.Obstacle.Attribute.GRID,grid)
handle=world.add_obstacle(obstacle,c.Pose3(c.Rotation3.from_matrix(np.eye(3)),np.zeros(3)))
values=np.broadcast_to((np.arange(9,dtype=np.float32)-4)[:,None,None]*.01,(9,9,9)).copy()
world.set_sdf_grid_values_from_host(handle,values);view.update()
inspector=c.create_world_inspector(view)
for x in [-.05,-.04,-.02,0.,.02,.04,.05,.08]:
    print(x,inspector.distance_to(handle,np.array([x,0.,0.])))
