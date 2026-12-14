"""ROS-free triangle-mesh validation with explicit virtual payload poses.

This is geometric validation, not a physical grasp constraint. Adjacent CAD
exclusions match the existing SDK/SRDF; all cross-arm pairs remain active.
"""
import numpy as np
import pinocchio as pin
import coal
from t701_pick.collision import DualCollisionGuard


class MeshValidator(DualCollisionGuard):
    def __init__(self,sdk_root):
        super().__init__(sdk_root,full_mesh=True)
        self.request=coal.CollisionRequest()

    def check_mesh(self,state,table,objects):
        q=self.configuration(state)
        pin.updateGeometryPlacements(self.model,self.data,self.geometry,self.geom_data,q)
        if pin.computeCollisions(self.geometry,self.geom_data,True):
            pair=next(p for p,r in zip(self.geometry.collisionPairs,self.geom_data.collisionResults) if r.isCollision())
            return {'safe':False,'pair':[self.geometry.geometryObjects[pair.first].name,self.geometry.geometryObjects[pair.second].name]}
        pin.updateFramePlacements(self.model,self.data)
        world=([{'name':'table',**table}] if table else [])+list(objects)
        generated=[]
        for item in world:
            name=item['name'];owner=item.get('allow_gripper')
            size=item['size'];rotation=np.asarray(item.get('rotation',np.eye(3)));position=item['position']
            if item.get('held_by'):
                side=item['held_by'];prefix=side[0]
                frame=self.data.oMf[self.model.getFrameId(prefix+'_joint7_link',pin.BODY)]
                if 'tcp_from_object' in item:
                    local=np.asarray(item['tcp_from_object'])
                    rotation=frame.rotation@local[:3,:3]
                    position=frame.translation+frame.rotation@(np.array([.180,0,0])+local[:3,3])
                    size=item.get('physical_size',item['size'])
                else:
                    rotation=frame.rotation
                    position=frame.translation+rotation@np.array([.188,0,0])
                    size=list(reversed(item.get('physical_size', [.035]*3)))
            elif owner:
                size=item.get('physical_size', [.035]*3)
            shape=coal.Box(*size);transform=coal.Transform3s(rotation,np.asarray(position,dtype=float))
            generated.append((name,shape,transform,item))
            for index,geometry in enumerate(self.geometry.geometryObjects):
                if owner and geometry.name.startswith(owner[0]+'_gripper'):
                    continue
                result=coal.CollisionResult()
                if coal.collide(self.shapes[index],self.geom_data.oMg[index],shape,transform,self.request,result):
                    return {'safe':False,'pair':[geometry.name,name]}
        for i,(a,sa,ta,ia) in enumerate(generated):
            for b,sb,tb,ib in generated[i+1:]:
                if ia.get('static') and ib.get('static'):
                    continue
                if 'table' in (a,b):
                    continue  # World/world contact and held-payload/table contact.
                if a.endswith('_plate_base') or b.endswith('_plate_base'):
                    distance=coal.distance(sa,ta,sb,tb,coal.DistanceRequest(),coal.DistanceResult())
                    if distance >= -1e-6:
                        continue  # Contact on the support surface is expected.
                if coal.collide(sa,ta,sb,tb,self.request,coal.CollisionResult()):
                    return {'safe':False,'pair':[a,b]}
        return {'safe':True}

    def validate(self,states,table,objects):
        for index,state in enumerate(states):
            result=self.check_mesh(state,table,objects)
            if not result['safe']:
                return {**result,'samples':index+1,'first_unsafe_sample':index}
        return {'safe':True,'samples':len(states),'geometry':'original triangle meshes / Coal BVH',
                'payload_transform':'joint7 @ [0.188,0,0], rotated with wrist',
                'cross_arm_pairs_enabled':True,'ros_required':False}
