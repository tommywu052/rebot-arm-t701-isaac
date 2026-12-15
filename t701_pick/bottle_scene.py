"""Isaac-only fixture and truth access. Never imported by perception or planning."""
import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
from isaacsim.core.experimental.prims import RigidPrim
from t701_pick.isaac_scene import box, material

RADIUS = .029
MASS = .16
LENGTH = .200
MINT = [.49, .68, .62]
CAP = [.39, .58, .54]


def populate(stage, seed, basket, yaw_override=None):
    for path in [p.GetPath() for p in stage.Traverse()
                 if p.GetName().endswith(('_clutter_cube','Carton','Place'))]:
        stage.RemovePrim(path)
    contact = UsdShade.Material.Get(stage, '/World/ContactMaterial')
    def bind(prim):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(contact, materialPurpose='physics')
    for item in basket:
        floor = item['name'].endswith('base')
        shape = box(stage, '/World/'+item['name'], item['position'], item['size'],
                    [.78,.44,.15] if floor else [.79,.255,.035])
        bind(shape.GetPrim())
    # Raised rim and reinforcing ribs are inside the solid collision envelope.
    for item in basket[1:]:
        p, s = np.array(item['position']), np.array(item['size'])
        outer = (p[:2]-np.array(basket[0]['position'][:2]))
        outer /= np.linalg.norm(outer)
        width = int(np.argmax(s))
        for i, t in enumerate([None, *np.arange(-s[width]*.45,s[width]*.46,.022)]):
            size = s.copy()
            center = p.copy()
            if t is None:
                center[2] += s[2]/2-.004
                size[2] = .008
            else:
                size[width] = .004
                center[width] += t
            center[:2] += outer*.0003
            rib = box(stage, '/World/'+item['name']+'_rib'+str(i), center.tolist(), size.tolist(),
                      [1.,.54,.15] if t is None else [.90,.36,.08])
            rib.GetPrim().RemoveAPI(UsdPhysics.CollisionAPI)
    x,y,yaw = np.random.default_rng(seed).uniform([.320,-.210,-90.],[.370,-.130,90.])
    if yaw_override is not None:
        if not -90<=yaw_override<=90:
            raise ValueError('Expected yaw in [-90,90]')
        yaw=yaw_override
    root = UsdGeom.Xform.Define(stage,'/World/Bottle')
    root.AddTranslateOp().Set(Gf.Vec3d(float(x),float(y),.100+RADIUS+.002))
    root.AddRotateZOp().Set(float(yaw))
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(MASS)
    dyn = PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim())
    dyn.CreateSolverPositionIterationCountAttr(32)
    dyn.CreateSolverVelocityIterationCountAttr(8)
    dyn.CreateEnableCCDAttr(True)

    def piece(name, center, length, radius, color, *, angle=0., rounded=False, colliding=True):
        path = '/World/Bottle/'+name
        shape = (UsdGeom.Capsule if rounded else UsdGeom.Cylinder).Define(stage,path)
        shape.CreateAxisAttr('X')
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(length)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        shape.AddRotateZOp().Set(float(angle))
        prim = shape.GetPrim()
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material(stage,'/World/Mat'+name,color))
        if colliding:
            UsdPhysics.CollisionAPI.Apply(prim)
            PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(.0006)
            bind(prim)
    piece('Barrel',(-.027,0.,0.),.146,RADIUS,MINT)
    piece('Gasket',(.047,0.,0.),.002,.0286,[.022,.026,.023])
    piece('Lid',(.054,0.,0.),.012,.0289,CAP)
    for sign, tip in [(-1,.094),(1,.088)]:
        piece('Post'+str(sign+1),((tip+.059)/2,sign*.0225,0.),tip-.059,.0059,CAP,rounded=True)
    piece('Handle',(.091,0.,0.),.0454,.006,CAP,angle=97.6,rounded=True)
    piece('BaseRing',(-.099,0.,0.),.0015,.0291,CAP,colliding=False)
    return RigidPrim('/World/Bottle'),dict(x_m=x,y_m=y,yaw_deg=yaw,diameter_m=2*RADIUS,
                                         length_m=LENGTH,mass_kg=MASS)


def add_oreo(stage,root):
    from isaacsim.core.experimental.utils.stage import add_reference_to_stage
    path='/World/Oreo'
    add_reference_to_stage(usd_path=str(root/'assets/snack_boxes/cookie_carton.usda'),path=path)
    prim=stage.GetPrimAtPath(path)
    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(.267,-.242,.118))
    UsdGeom.XformCommonAPI(prim).SetRotate(Gf.Vec3f(0.,0.,9.))
    for child in prim.GetChildren():
        if child.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(child).Bind(
                UsdShade.Material.Get(stage,'/World/ContactMaterial'),materialPurpose='physics')
    return RigidPrim(path)
