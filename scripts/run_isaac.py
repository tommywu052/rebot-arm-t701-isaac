"""T701 RGB-D tabletop pick-and-place, Isaac Sim 6.0.1 native APIs.

Launch with Isaac Sim's python.bat, not the system Python interpreter.
No hardware SDK imports; only rendered sensor data is used to plan the grasp.
"""
from pathlib import Path
import argparse
import json
import hashlib
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_urdf import prepare

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--perception-only", action="store_true")
parser.add_argument("--keep-open", action="store_true")
parser.add_argument("--record-video", action="store_true")
parser.add_argument("--spawn-xy", type=float, nargs=2, metavar=("X", "Y"), default=[.30, -.22],
                    help="Scene randomization input only; never used by perception or planning")
parser.add_argument("--lift-height", type=float, default=.12)
parser.add_argument("--trial-label", default="")
parser.add_argument("--sdk-host", default="127.0.0.1")
parser.add_argument("--sdk-port", type=int, default=18701)
parser.add_argument("--output", default=str(ROOT / "outputs/run-sdk"))
args, _ = parser.parse_known_args()
output = Path(args.output).resolve()
output.mkdir(parents=True, exist_ok=True)
(output / "events.jsonl").write_text("", encoding="utf-8")
(output / "report.json").write_text(json.dumps({"status": "running", "isaac_sim": "6.0.1"}), encoding="utf-8")
urdf = prepare()

from isaacsim import SimulationApp
app = SimulationApp({"headless": args.headless, "renderer": "RaytracedLighting",
                     "width": 1280, "height": 800})

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from scipy.spatial.transform import Rotation
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade, PhysxSchema
from isaacsim.core.experimental.utils.stage import create_new_stage, add_reference_to_stage
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
from t701_pick.geometry import optical_pose
from t701_pick.sdk_client import SDKArmClient
from t701_pick.perception import detect_red_cube
from t701_pick.task import TOOL_DOWN, pick_plan
from t701_pick.appearance import build_colored_asset

video = None
arm = None


def log(event, **fields):
    record = {"event": event, **fields}
    print("T701 " + json.dumps(record), flush=True)
    with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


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


def sensor(path, eye, target, resolution):
    transform = optical_pose(eye, target)
    usd_rotation = transform[:3, :3] @ np.diag([1., -1., -1.])
    xyzw = Rotation.from_matrix(usd_rotation).as_quat()
    camera = RtxCamera(path, tick_rate=30., translations=np.array(eye),
                       orientations=xyzw[[3, 0, 1, 2]])
    camera.camera.set_focal_lengths(18.)
    camera.camera.set_apertures(horizontal_apertures=24., vertical_apertures=18.)
    camera.camera.set_clipping_ranges(.01, 10.)
    stream = CameraSensor(camera, resolution=resolution,
                           annotators=["rgb", "distance_to_image_plane"])
    h, w = resolution
    intrinsics = np.array([[w * 18 / 24, 0, w / 2], [0, h * 18 / 18, h / 2], [0, 0, 1.]])
    return stream, intrinsics, transform


def main():
    global video, arm
    extensions = omni.kit.app.get_app().get_extension_manager()
    extensions.set_extension_enabled_immediate("omni.scene.optimizer.core", True)
    extensions.set_extension_enabled_immediate("isaacsim.robot.schema", True)
    from isaacsim.asset.importer.urdf.impl import URDFImporter, URDFImporterConfig

    usd_cache = ROOT / "outputs/assets/usd"
    usd_cache.mkdir(parents=True, exist_ok=True)
    cache_marker = usd_cache / "import_path.txt"
    fingerprint = hashlib.sha256(urdf.read_bytes() + b"isaac-6.0.1-convex-decomposition-force-800-40").hexdigest()
    cache_hash = usd_cache / "import_hash.txt"
    if (cache_marker.exists() and cache_hash.exists() and cache_hash.read_text() == fingerprint
            and Path(cache_marker.read_text().strip()).exists()):
        robot_usd = cache_marker.read_text().strip()
    else:
        log("import_start", urdf=str(urdf))
        config = URDFImporterConfig(urdf_path=str(urdf), usd_path=str(usd_cache), fix_base=True,
            collision_type="Convex Decomposition", allow_self_collision=False,
            joint_drive_type="force", joint_target_type="position",
            override_joint_stiffness=800., override_joint_damping=40.)
        robot_usd = URDFImporter(config).import_urdf()
        if not robot_usd:
            raise RuntimeError("T701 URDF import failed")
        cache_marker.write_text(str(robot_usd), encoding="utf-8")
        cache_hash.write_text(fingerprint, encoding="utf-8")
        log("import_complete", usd=str(robot_usd))

    create_new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    SimulationManager.set_physics_dt(1 / 120, physics_scene="/World/PhysicsScene")
    scene_api = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    scene_api.CreateTimeStepsPerSecondAttr(120)
    scene_api.CreateEnableCCDAttr(True)
    scene_api.CreateEnableGPUDynamicsAttr(False)
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(700.)
    robot_usd = build_colored_asset(robot_usd)
    add_reference_to_stage(usd_path=str(robot_usd), path="/World/T701")
    table_z, size = .10, .035
    cube_start = np.array([*args.spawn_xy, table_z + size / 2 + .002])
    if not (.25 <= cube_start[0] <= .37 and -.28 <= cube_start[1] <= -.20):
        raise ValueError("Spawn must lie within the tabletop randomization rectangle")
    log("scene_setup", spawn_position=cube_start.tolist(), trial=args.trial_label)
    place = np.array([.30, -.32, table_z + size / 2])
    box(stage, "/World/Table", [.37, -.10, table_z - .025], [.40, .65, .05], [.30, .34, .38])
    box(stage, "/World/Floor", [0, 0, -.04], [3., 3., .05], [.13, .15, .18])
    box(stage, "/World/Cube", cube_start, [size] * 3, [.85, .025, .025], dynamic=True)
    # A thin visual-only marker; it must not become a second table collider.
    marker = box(stage, "/World/PlaceZone", [place[0], place[1], table_z + .0002],
                 [.07, .07, .0002], [.1, .55, .2])
    marker.GetPrim().RemoveAPI(UsdPhysics.CollisionAPI)
    friction = UsdShade.Material.Define(stage, "/World/ContactMaterial")
    api = UsdPhysics.MaterialAPI.Apply(friction.GetPrim())
    api.CreateStaticFrictionAttr(1.5)
    api.CreateDynamicFrictionAttr(1.2)
    api.CreateRestitutionAttr(0.)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(friction, materialPurpose="physics")
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            articulation_api.CreateSolverPositionIterationCountAttr(32)
            articulation_api.CreateSolverVelocityIterationCountAttr(8)

    head, intrinsics, world_from_optical = sensor("/World/HeadCamera", [.07, 0., .78], [.32, -.15, .10], (480, 640))
    overview, _, _ = sensor("/World/OverviewCamera", [1.10, -.95, .85], [.12, -.05, .30], (600, 800))
    robot = Articulation("/World/T701")
    cube = RigidPrim("/World/Cube")
    arm = SDKArmClient(args.sdk_host, args.sdk_port)
    log("sdk_connected", **arm.metadata)
    arm_indices = robot.get_dof_indices(arm.names).numpy().astype(int)
    finger_indices = robot.get_dof_indices(["A_r_gripperA", "A_r_gripperB"]).numpy().astype(int)
    # Lifted initial posture: avoid placing hanging fingers through the tabletop.
    ready = arm.ik([.30, -.22, .2375], TOOL_DOWN)
    initial = np.zeros(len(robot.dof_names), dtype=np.float32)
    initial[arm_indices] = ready
    initial[finger_indices] = [.0375, -.0375]
    robot.set_default_state(dof_positions=initial)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    app.update()
    robot.reset_to_default_state()
    robot.set_dof_gains(stiffnesses=800., dampings=40.)
    robot.set_dof_gains(stiffnesses=1500., dampings=20., dof_indices=finger_indices.tolist())
    robot.set_dof_max_efforts(30., dof_indices=finger_indices.tolist())
    command = initial.copy()
    phase_name = "initializing"

    def step(count=1):
        for _ in range(count):
            if not app.is_running():
                raise RuntimeError("Simulation closed")
            robot.set_dof_position_targets(command)
            app.update()
            if video is not None:
                video.capture(SimulationManager.get_simulation_time(), phase_name, overview, head)

    def capture(name):
        for stream, prefix in [(head, "head"), (overview, "overview")]:
            data, _ = stream.get_data("rgb")
            if data is not None:
                Image.fromarray(data.numpy()[..., :3]).save(output / f"{prefix}_{name}.png")

    step(100)
    log("ready", dof_names=robot.dof_names)
    capture("start")
    rgb, _ = head.get_data("rgb")
    depth, _ = head.get_data("distance_to_image_plane")
    if rgb is None or depth is None:
        raise RuntimeError("RGB-D camera did not produce data")
    np.savez_compressed(output / "observation.npz", rgb=rgb.numpy(), depth=depth.numpy(),
                        intrinsics=intrinsics, world_from_optical=world_from_optical)
    detection = detect_red_cube(rgb.numpy(), depth.numpy(), intrinsics, world_from_optical, table_z, size)
    measured = cube.get_world_poses()[0].numpy()[0]
    # Ground truth is used only for evaluation, never passed to detection/planning.
    detection_error = float(np.linalg.norm(detection.position - measured))
    log("detected", position=detection.position.tolist(), ground_truth=measured.tolist(),
        error_m=detection_error, pixels=detection.pixels)
    if detection_error > .015:
        raise RuntimeError("RGB-D localization error exceeds 15 mm")
    if args.record_video:
        from t701_pick.video import ReviewVideo
        video = ReviewVideo(output / "t701_pick_place.mp4", trial_label=args.trial_label)
        video.localization = detection.position.copy()
        phase_name = "object detected"
        step(60)
    report = {"status": "passed", "isaac_sim": "6.0.1", "detection_error_m": detection_error, "mode": "perception",
              "trial": args.trial_label, "initial_ground_truth": measured.tolist(),
              "detected_position": detection.position.tolist(), "ik_backend": "t701_sdk_wsl",
              "sdk_metadata": arm.metadata}
    if not args.perception_only:
        plan = pick_plan(detection.position, place, size, lift_height=args.lift_height)
        # Preflight every Cartesian sample before executing any part of the pick.
        trajectories = []
        seed = ready
        current_position = arm.fk(seed)[:3, 3]
        for waypoint in plan:
            points = []
            for alpha in np.linspace(0, 1, 25)[1:]:
                target = (1 - alpha) * current_position + alpha * waypoint.position
                next_q = arm.ik(target, TOOL_DOWN, seed)
                if np.max(np.abs(next_q - seed)) > .20:
                    raise RuntimeError("IK branch jump during preflight")
                seed = next_q
                points.append(seed)
            trajectories.append(np.array(points))
            current_position = waypoint.position
        lifted = False
        previous_gap = .075
        trace = []
        for waypoint, trajectory in zip(plan, trajectories):
            phase_name = waypoint.name
            start_q = command[arm_indices].copy()
            segment_start = SimulationManager.get_simulation_time()
            while True:
                elapsed = SimulationManager.get_simulation_time() - segment_start
                alpha = min(1., elapsed / waypoint.seconds)
                phase = alpha * len(trajectory)
                lo = min(int(phase), len(trajectory) - 1)
                q0 = start_q if lo == 0 else trajectory[lo - 1]
                q1 = trajectory[lo]
                command[arm_indices] = q0 + (q1 - q0) * (phase - int(phase) if alpha < 1 else 1.)
                gap = previous_gap + (waypoint.opening - previous_gap) * alpha
                command[finger_indices] = [gap / 2, -gap / 2]
                step()
                trace.append([SimulationManager.get_simulation_time(), *command.tolist()])
                if alpha >= 1.:
                    break
            previous_gap = waypoint.opening
            step(20)
            position = cube.get_world_poses()[0].numpy()[0]
            actual_q = robot.get_dof_positions().numpy()[0, arm_indices]
            tcp_error = float(np.linalg.norm(arm.fk(actual_q)[:3, 3] - waypoint.position))
            log(waypoint.name, object_position=position.tolist(), tcp_error_m=tcp_error)
            capture(waypoint.name)
            if tcp_error > .025:
                raise RuntimeError(f"Tracking failed during {waypoint.name}")
            if waypoint.name == "lift":
                lifted = bool(position[2] > table_z + size / 2 + .06)
                if not lifted:
                    raise RuntimeError("Grasp failed: cube did not rise with the fingers")
        step(90)
        final = cube.get_world_poses()[0].numpy()[0]
        placed = bool(np.linalg.norm(final[:2] - place[:2]) < .035 and abs(final[2] - place[2]) < .01)
        report.update(mode="pick_place", lifted=lifted, placed=placed, final_position=final.tolist())
        np.savez_compressed(output / "joint_targets.npz", trace=np.asarray(trace),
                            dof_names=np.array(robot.dof_names))
        if not placed:
            raise RuntimeError("Cube was not placed inside the target zone")
    if video is not None:
        phase_name = "complete - placed successfully"
        step(90)
        video.close()
        report.update(video=str(video.path), video_frames=video.frames, video_fps=video.fps)
        video = None
    report["sdk_rpc_statistics"] = dict(arm.statistics)
    stage.Export(str(output / "scene.usda"))
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    capture("final")
    log("complete", **report)
    if args.keep_open and not args.headless:
        while app.is_running():
            step()
    timeline.stop()


exit_code = 0
try:
    main()
except Exception as exc:
    exit_code = 1
    log("failed", error=str(exc))
    (output / "report.json").write_text(json.dumps({"status": "failed", "isaac_sim": "6.0.1", "error": str(exc)}, indent=2), encoding="utf-8")
    traceback.print_exc()
finally:
    try:
        if video is not None:
            video.close()
    finally:
        if arm is not None:
            arm.close()
        app.close()
sys.exit(exit_code)
