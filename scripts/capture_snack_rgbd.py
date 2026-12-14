"""Capture a rectified virtual head rig and rotated snack assets in Isaac 6.0.1.

The nominal rig is an ideal D435i-like prototype, not a calibrated device model.
Ground truth is written separately and never included in observation.npz.
"""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, default=ROOT / 'outputs/snack-vision/capture')
parser.add_argument('--headless', action='store_true')
parser.add_argument('--baseline', type=float, default=.05, help='Nominal virtual baseline, meters')
parser.add_argument('--yaw', type=float, nargs=2, default=[30., -35.])
args = parser.parse_args()
if not 0 < args.baseline < .2:
    parser.error('baseline must be between 0 and 0.2 m')
args.output.mkdir(parents=True, exist_ok=True)

from isaacsim import SimulationApp
app = SimulationApp({'headless': args.headless, 'renderer': 'RaytracedLighting'})
try:
    import numpy as np
    from PIL import Image
    import omni.usd
    import omni.timeline
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, PhysxSchema
    from isaacsim.core.experimental.utils.stage import create_new_stage, add_reference_to_stage
    from t701_pick.geometry import optical_pose
    from t701_pick.isaac_scene import box, sensor

    create_new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    light = UsdLux.DomeLight.Define(stage, '/World/Light')
    light.CreateIntensityAttr(1500.)
    robot = ROOT / 'outputs/assets/T701_reference_colors.usda'
    if not robot.exists():
        raise FileNotFoundError(robot)
    add_reference_to_stage(usd_path=str(robot), path='/World/T701')
    box(stage, '/World/Table', [.47, 0., .075], [.60, 1.24, .05], [.30, .34, .38])
    truth = {}
    for name, filename, y, yaw in zip(('oreo', 'chips'), ('cookie_carton.usda', 'chip_carton.usda'),
                                       (.225, -.225), args.yaw):
        path = '/World/' + name
        add_reference_to_stage(usd_path=str(ROOT / 'assets/snack_boxes' / filename), path=path)
        xf = UsdGeom.XformCommonAPI(stage.GetPrimAtPath(path))
        xf.SetTranslate(Gf.Vec3d(.335, y, .116))
        xf.SetRotate(Gf.Vec3f(0., 0., yaw))
        a = np.deg2rad(yaw)
        pose = np.array([[np.cos(a), -np.sin(a), 0, .335],
                         [np.sin(a), np.cos(a), 0, y], [0, 0, 1, .116], [0, 0, 0, 1]])
        truth[name] = pose.tolist()
    eye, target = np.array([.07, 0., .90]), np.array([.335, 0., .10])
    optical = optical_pose(eye, target)
    offset = optical[:3, 0] * args.baseline
    left, k, optical = sensor('/World/HeadD435i/Left', eye, target, (480, 640), focal_length=12.)
    right, _, right_pose = sensor('/World/HeadD435i/Right', eye + offset, target + offset,
                                  (480, 640), focal_length=12.)
    # Freeze the visual fixture, but advance the timeline for CameraSensor ticks.
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_play_every_frame(True)
    timeline.play()
    for _ in range(100):
        app.update()
    def frame(camera, channel):
        value, _ = camera.get_data(channel)
        if value is None:
            raise RuntimeError('No rendered camera output: ' + channel)
        return value.numpy()
    rgb = frame(left, 'rgb')[..., :3]
    rgb_right = frame(right, 'rgb')[..., :3]
    depth = frame(left, 'distance_to_image_plane').squeeze().astype(np.float32)
    Image.fromarray(rgb).save(args.output / 'left.png')
    Image.fromarray(rgb_right).save(args.output / 'right.png')
    np.savez_compressed(args.output / 'observation.npz', rgb=rgb, right_rgb=rgb_right,
                        depth_m=depth, K=k, world_from_optical=optical, baseline_m=args.baseline)
    (args.output / 'calibration.json').write_text(json.dumps({
        'model': 'ideal rectified virtual rig; nominal D435i-like baseline',
        'hardware_calibrated': False, 'rgb_aligned_to': 'left_optical',
        'K': k.tolist(), 'world_from_left_optical': optical.tolist(),
        'world_from_right_optical': right_pose.tolist(), 'baseline_m': args.baseline,
        'depth_convention': 'optical Z meters', 'resolution_hw': [480, 640],
        'limitations': ['RGB coincides with left camera', 'no IR projector or depth noise',
                       'head mounting extrinsics are provisional', 'static capture, no grasp execution']}, indent=2))
    (args.output / 'evaluation_ground_truth.json').write_text(json.dumps(truth, indent=2))
    stage.GetRootLayer().Export(str(args.output / 'scene.usda'))
    (args.output / 'report.json').write_text(json.dumps({'status': 'captured', 'objects': list(truth),
                                                        'yaw_degrees': args.yaw}, indent=2))
    timeline.stop()
except BaseException:
    import traceback
    detail = traceback.format_exc()
    print(detail, flush=True)
    (args.output / 'report.json').write_text(json.dumps({'status': 'failed', 'error': detail}, indent=2))
    raise
finally:
    app.close()
