"""Isaac 6.0.1 scene helpers; import only after SimulationApp starts."""
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
from t701_pick.geometry import optical_pose


def material(stage, path, color):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.65)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def box(stage, path, position, scale, color, dynamic=False):
    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1.)
    UsdGeom.XformCommonAPI(shape).SetTranslate(Gf.Vec3d(*position))
    UsdGeom.XformCommonAPI(shape).SetScale(Gf.Vec3f(*scale))
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material(stage, path + "Material", color))
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    PhysxSchema.PhysxCollisionAPI.Apply(shape.GetPrim()).CreateContactOffsetAttr(.001)
    if dynamic:
        UsdPhysics.RigidBodyAPI.Apply(shape.GetPrim())
        UsdPhysics.MassAPI.Apply(shape.GetPrim()).CreateMassAttr(.03)
    return shape


def sensor(path, eye, target, resolution, focal_length=18., *, tick_rate=30.):
    transform = optical_pose(eye, target)
    rotation = transform[:3, :3] @ np.diag([1., -1., -1.])
    xyzw = Rotation.from_matrix(rotation).as_quat()
    camera = RtxCamera(path, tick_rate=tick_rate, translations=np.array(eye), orientations=xyzw[[3, 0, 1, 2]])
    camera.camera.set_focal_lengths(focal_length)
    camera.camera.set_apertures(horizontal_apertures=24., vertical_apertures=18.)
    camera.camera.set_clipping_ranges(.01, 10.)
    stream = CameraSensor(camera, resolution=resolution, annotators=["rgb", "distance_to_image_plane"])
    height, width = resolution
    k = np.array([[width * focal_length / 24, 0, width / 2], [0, height * focal_length / 18, height / 2], [0, 0, 1.]])
    return stream, k, transform


def wrist_sensor(stage, link, resolution, tick_rate, *, depth=False):
    mount_path = str(link.GetPath().AppendChild("WristCameraMount"))
    mount = UsdGeom.Xform.Define(stage, mount_path)
    eye = [.105, 0., .05]
    transform = optical_pose(eye, [.235, 0., 0.])
    xyzw = Rotation.from_matrix(transform[:3, :3] @ np.diag([1., -1., -1.])).as_quat()
    mount.AddTranslateOp().Set(Gf.Vec3d(*eye))
    mount.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Quatf(float(xyzw[3]), Gf.Vec3f(*xyzw[:3].tolist())))
    camera = RtxCamera(mount_path + "/Camera", tick_rate=tick_rate)
    camera.camera.set_focal_lengths(12.)
    camera.camera.set_apertures(horizontal_apertures=24., vertical_apertures=18.)
    camera.camera.set_clipping_ranges(.01, 10.)
    return CameraSensor(camera, resolution=resolution,
                        annotators=["rgb", "distance_to_image_plane"] if depth else ["rgb"])
