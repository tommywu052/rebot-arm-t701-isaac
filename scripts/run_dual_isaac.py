"""Two randomized objects, two SDK arms, mesh collision preflight + lookahead."""
from pathlib import Path
import argparse
import json
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_urdf import prepare
from t701_pick.gr00t_spec import EXECUTION_HORIZON, FPS, HEIGHT, MAX_POLICY_STEPS, WIDTH

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--seed", type=int, default=20261208)
parser.add_argument('--obstacle-count',type=int,default=0)
parser.add_argument("--trial-label", default="Dual arm")
parser.add_argument("--planner", choices=("sdk", "moveit",'direct'), default="sdk")
parser.add_argument("--planning-pipeline", default="ompl")
parser.add_argument("--output", default=str(ROOT / "outputs/dual-sdk-601"))
parser.add_argument("--gr00t-mode", choices=("collect", "expert", "policy", "dagger", "replay"))
parser.add_argument("--scene", choices=("cubes", "snack-boxes"), default="cubes")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--max-attempts", type=int)
parser.add_argument("--dagger-correction", choices=("grasp", "release", "failed-rollout", "carry-timeout", "carry-early"), default="grasp",
                    help="Use carry-early for sustained drift while holding both cubes, or carry-timeout for held cubes after timeout.")
parser.add_argument("--dagger-carry-reference", type=Path, help="Expert joint poses for early carry interventions.")
parser.add_argument("--dagger-release-contact-risk", choices=("takeover", "observe"),
                    help="Release DAgger only. Defaults to observing the predicted clearance.")
parser.add_argument("--dagger-retreat-to-ready", action="store_true",
                    help="If vertical withdrawal fails, try a validated cuMotion path to the start posture.")
parser.add_argument("--dagger-lift-on-release", action="store_true",
                    help="If opening in place fails validation, try opening along a 3 mm upward path.")
parser.add_argument("--dagger-audit-seed", type=int, action="append", default=[])
parser.add_argument("--wrist-cameras", action="store_true")
parser.add_argument("--replay-source", type=Path, action="append", default=[])
parser.add_argument("--replay-offset", type=int, default=0)
parser.add_argument("--replay-align-takeover", action="store_true")
parser.add_argument("--policy-port", type=int, default=18707)
parser.add_argument("--policy-collision-guard", choices=("enforce", "observe"), default="enforce")
parser.add_argument("--policy-max-steps", type=int, default=MAX_POLICY_STEPS)
args, _ = parser.parse_known_args()
if (args.dagger_correction == "carry-early") != bool(args.dagger_carry_reference):
    parser.error("--dagger-carry-reference is required for carry-early and applies only to that mode")
if args.dagger_carry_reference and args.gr00t_mode != "dagger":
    parser.error("Early carry interventions require --gr00t-mode dagger")
if args.gr00t_mode and (args.episodes < 1 or args.obstacle_count or args.planner != "direct"
                        or args.planning_pipeline != "cumotion"):
    parser.error("GR00T runs require positive episodes, zero obstacles and --planner direct")
if args.scene == "snack-boxes" and args.gr00t_mode not in ("expert", "collect"):
    parser.error("The snack-box scene currently supports cuMotion expert and collection runs")
release_dagger = args.gr00t_mode == "dagger" and args.dagger_correction == "release"
if (args.dagger_retreat_to_ready or args.dagger_lift_on_release) and (
        args.gr00t_mode != "dagger" or args.dagger_correction == "grasp"):
    parser.error("Alternative release paths require release or failed-rollout DAgger collection")
if (args.dagger_release_contact_risk or args.dagger_audit_seed) and not release_dagger:
    parser.error("Release risk observation and audit seeds require --gr00t-mode dagger --dagger-correction release")
if args.dagger_audit_seed and (args.dagger_release_contact_risk == "takeover" or args.max_attempts is not None):
    parser.error("A DAgger audit uses observe mode and the supplied seeds as its attempt budget")
if args.policy_collision_guard == "observe" and args.gr00t_mode != "policy":
    parser.error("Collision observation mode is available only for GR00T simulation evaluation")
if args.policy_max_steps < EXECUTION_HORIZON or args.policy_max_steps % EXECUTION_HORIZON:
    parser.error("--policy-max-steps must be a positive multiple of the policy action chunk size")
if (args.gr00t_mode == "replay") != bool(args.replay_source):
    parser.error("--replay-source is required for replay mode")
if args.gr00t_mode == "replay" and not args.wrist_cameras:
    parser.error("Replay adds wrists to existing head recordings and requires --wrist-cameras")
if args.replay_offset < 0 or (args.replay_offset and args.gr00t_mode != "replay"):
    parser.error("--replay-offset requires a nonnegative offset in replay mode")
if args.replay_align_takeover and args.gr00t_mode != "replay":
    parser.error("--replay-align-takeover is available only for camera replay")
if args.wrist_cameras and not args.gr00t_mode:
    parser.error("--wrist-cameras requires a GR00T mode")
output = Path(args.output).resolve()
output.mkdir(parents=True, exist_ok=True)
(output / "events.jsonl").write_text("")
(output / "report.json").write_text(json.dumps({"status": "running", "seed": args.seed}))
urdf = None if args.gr00t_mode in ("policy", "replay") else prepare()
if args.planner == 'direct' and args.gr00t_mode not in ('policy', 'replay'):
    from t701_pick.native_loader import load_pinned_cumotion
    load_pinned_cumotion()

from isaacsim import SimulationApp
app = SimulationApp({"headless": args.headless, "renderer": "RaytracedLighting",
                     "width": 320 if args.gr00t_mode else 1280, "height": 240 if args.gr00t_mode else 800,
                     "disable_viewport_updates": bool(args.gr00t_mode)})
import numpy as np
import omni.usd
import omni.timeline
import omni.kit.app
from PIL import Image
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, UsdShade, PhysxSchema
from isaacsim.core.experimental.utils.stage import create_new_stage, add_reference_to_stage
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from t701_pick.isaac_scene import box, sensor, wrist_sensor
from t701_pick.sdk_client import SDKArmClient
from t701_pick.perception import detect_color_cube
from t701_pick.task import TOOL_DOWN
from t701_pick.dual_plan import (SIDES, SNACK_BOX_SIZE, SNACK_TABLE, TABLE, build_plan, placements,
                                query_clearance, snack_clutter, state_of)
from t701_pick.video import ReviewVideo
from t701_pick.appearance import REVISION, build_colored_asset
from t701_pick.moveit_client import MoveItClient
from t701_pick.obstacles import tabletop_obstacles

arms, video = {}, None
moveit = None
report = {"status": "running", "seed": args.seed, "ik_backend": "t701_sdk_wsl", "mode": "dual_pick_place"}
obstacles=tabletop_obstacles(args.seed,args.obstacle_count)
report.update(obstacles=obstacles,obstacle_source='known static simulation geometry; cubes localized by head RGB-D')
(output/'obstacles.json').write_text(json.dumps(obstacles,indent=2))
snack_boxes = args.scene == "snack-boxes"
table = SNACK_TABLE if snack_boxes else TABLE
if snack_boxes:
    report.update(scene=args.scene, table=table,
                  obstacle_source="randomized static clutter; carton tops localized by head depth")


def log(event, **fields):
    record = {"event": event, **fields}
    print("T701_DUAL " + json.dumps(record), flush=True)
    with (output / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def setup_scene():
    manager = omni.kit.app.get_app().get_extension_manager()
    manager.set_extension_enabled_immediate("omni.scene.optimizer.core", True)
    manager.set_extension_enabled_immediate("isaacsim.robot.schema", True)
    from isaacsim.asset.importer.urdf.impl import URDFImporter, URDFImporterConfig
    cache = ROOT / "outputs/assets/usd-dual"
    cache.mkdir(exist_ok=True, parents=True)
    marker = cache / "path.txt"
    if marker.exists() and Path(marker.read_text()).exists():
        asset = marker.read_text()
    else:
        log("import_start")
        asset = URDFImporter(URDFImporterConfig(urdf_path=str(urdf or prepare()), usd_path=str(cache), fix_base=True,
            allow_self_collision=True, collision_type="Convex Decomposition", joint_drive_type="force",
            joint_target_type="position", override_joint_stiffness=3000., override_joint_damping=90.)).import_urdf()
        if not asset:
            raise RuntimeError("Dual URDF import failed")
        marker.write_text(str(asset))
        log("import_complete", asset=str(asset))
    create_new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    physx = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    physx.CreateTimeStepsPerSecondAttr(120)
    physx.CreateEnableCCDAttr(True)
    physx.CreateEnableGPUDynamicsAttr(False)
    SimulationManager.set_physics_dt(1 / 120, physics_scene="/World/PhysicsScene")
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(700.)
    asset = build_colored_asset(asset)
    report.update(appearance_asset=str(asset), appearance_revision=REVISION)
    add_reference_to_stage(usd_path=str(asset), path="/World/T701")
    bodies = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[prim.GetName()] = prim
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            settings = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            settings.CreateEnabledSelfCollisionsAttr(True)
            settings.CreateSolverPositionIterationCountAttr(32)
            settings.CreateSolverVelocityIterationCountAttr(8)
    # Explicit CAD wrist exclusions; all cross-arm collision pairs stay enabled.
    for prefix in ("l", "r"):
        first, second = bodies[f"{prefix}_joint5_link"], bodies[f"{prefix}_joint7_link"]
        UsdPhysics.FilteredPairsAPI.Apply(first).CreateFilteredPairsRel().AddTarget(second.GetPath())
    box(stage, "/World/Table", table["position"], table["size"], [.30, .34, .38])
    box(stage, "/World/Floor", [0, 0, -.04], [3., 3., .05], [.13, .15, .18])
    spawns = placements(args.seed, snack_boxes=snack_boxes)
    for obstacle in obstacles:
        box(stage,'/World/'+obstacle['name'],obstacle['position'],obstacle['size'],[.55,.32,.12])
    place_y, place_z = (.36, .116) if snack_boxes else (.34, .1175)
    places = {"left": np.array([.30, place_y, place_z]), "right": np.array([.30, -place_y, place_z])}
    colors = {"left": [.025, .05, .85], "right": [.85, .025, .025]}
    cubes = {}
    for side, filename in zip(SIDES, ("cookie_carton.usda", "chip_carton.usda")):
        payload_path = f"/World/{side}Carton" if snack_boxes else f"/World/{side}Cube"
        if snack_boxes:
            add_reference_to_stage(usd_path=str(ROOT / "assets" / "snack_boxes" / filename), path=payload_path)
            payload = stage.GetPrimAtPath(payload_path)
            UsdGeom.XformCommonAPI(payload).SetTranslate(Gf.Vec3d(*spawns[side]))
        else:
            box(stage, payload_path, spawns[side], [.035] * 3, colors[side], dynamic=True)
        marker_size = [.122, .090, .0002] if snack_boxes else [.075, .075, .0002]
        marker_box = box(stage, f"/World/{side}Place", [*places[side][:2], .1002], marker_size,
                         [.72, .62, .06] if side == "left" else [.10, .55, .20])
        marker_box.GetPrim().RemoveAPI(UsdPhysics.CollisionAPI)
        cubes[side] = RigidPrim(payload_path)
    if snack_boxes:
        for side, item in zip(SIDES, snack_clutter(args.seed)):
            box(stage, f"/World/{item['name']}", item["position"], item["size"], colors[side])
    friction = UsdShade.Material.Define(stage, "/World/ContactMaterial")
    mat = UsdPhysics.MaterialAPI.Apply(friction.GetPrim())
    mat.CreateStaticFrictionAttr(1.5)
    mat.CreateDynamicFrictionAttr(1.2)
    mat.CreateRestitutionAttr(0.)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(friction, materialPurpose="physics")
    initializer = globals().get('scene_initializer')
    if initializer is not None:
        initializer(stage)
    head = intrinsics = optical = None
    if args.gr00t_mode != "replay":
        head, intrinsics, optical = sensor("/World/HeadCamera", [.07, 0., .90], [.32, 0., .10],
                                          (HEIGHT, WIDTH) if args.gr00t_mode else (600, 800),
                                          tick_rate=FPS if args.gr00t_mode else 30.)
    overview = None
    if not args.gr00t_mode:
        overview, _, _ = sensor("/World/OverviewCamera", [1.25, -.65, .85], [.15, 0., .30], (600, 800))
    robot = Articulation("/World/T701")
    indices, fingers, initial_q = {}, {}, {}
    for side in SIDES:
        arms[side] = SDKArmClient(side=side, timeout=180.)
        indices[side] = robot.get_dof_indices(arms[side].names).numpy().astype(int)
        prefix = "l" if side == "left" else "r"
        fingers[side] = robot.get_dof_indices([f"A_{prefix}_gripperA", f"A_{prefix}_gripperB"]).numpy().astype(int)
        initial_q[side] = arms[side].ik([.24, (.34 if side == "left" else -.34), .2375], TOOL_DOWN)
    gaps = {s: .075 for s in SIDES}
    initial_check = query_clearance(arms["right"], [state_of(initial_q, gaps)], obstacles, table=table)
    if not initial_check["safe"]:
        raise RuntimeError(f"Unsafe initial posture: {initial_check}")
    command = np.zeros(len(robot.dof_names), dtype=np.float32)
    def set_command(state):
        for side in SIDES:
            command[indices[side]] = state[side]
            gap = state["openings"][side]
            command[fingers[side]] = [gap / 2, -gap / 2]
    set_command(state_of(initial_q, gaps))
    robot.set_default_state(dof_positions=command.copy())
    timeline = omni.timeline.get_timeline_interface()
    if args.gr00t_mode:
        timeline.set_target_framerate(30)
        timeline.set_play_every_frame(True)
    timeline.play()
    app.update()
    robot.reset_to_default_state()
    robot.set_dof_gains(stiffnesses=3000., dampings=90.)
    for side in SIDES:
        robot.set_dof_gains(stiffnesses=1500., dampings=20., dof_indices=fingers[side].tolist())
        robot.set_dof_max_efforts(30., dof_indices=fingers[side].tolist())
    wrists = {f"{side}_wrist": wrist_sensor(stage, bodies[f"{side[0]}_joint7_link"], (HEIGHT, WIDTH), FPS)
              for side in SIDES} if args.wrist_cameras else {}
    return stage, cubes, places, head, overview, intrinsics, optical, robot, indices, fingers, initial_q, command, set_command, timeline, wrists


def main():
    global video, moveit
    if args.planner == 'moveit':
        moveit = MoveItClient(pipeline=args.planning_pipeline)
        report['planner'] = moveit.metadata
    elif args.planner == 'direct' and args.gr00t_mode not in ('policy', 'replay'):
        from t701_pick.direct_cumotion import DirectCuMotion
        moveit=DirectCuMotion(output, table=table, payload_size=SNACK_BOX_SIZE if snack_boxes else None)
        report['planner']=moveit.metadata
        report['backend']='direct'
    (stage, cubes, places, head, overview, intrinsics, optical, robot, indices, fingers,
     initial_q, command, set_command, timeline, wrists) = setup_scene()
    if args.gr00t_mode:
        from t701_pick.gr00t_sim import run_batch

        def reset_clutter(seed):
            items = snack_clutter(seed)
            for item in items:
                prim = stage.GetPrimAtPath(f"/World/{item['name']}")
                UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(*item["position"]))
            return items

        report.update(run_batch(args, output, app, SimulationManager, arms, moveit,
                                cubes, places, head, intrinsics, optical, robot, indices,
                                fingers, initial_q, command, set_command, wrists,
                                reset_clutter=reset_clutter if snack_boxes else None))
        timeline.stop()
        return
    phase = "initializing"
    monitor_objects = None
    predict = None
    last_guard_time = -1.
    runtime_checks = 0
    runtime_min = float("inf")
    runtime_inter_arm_min = float("inf")
    trace = []

    def step(count=1):
        nonlocal last_guard_time, runtime_checks, runtime_min, runtime_inter_arm_min
        for _ in range(count):
            if (output / 'cancel.request').exists():
                raise RuntimeError('Skill canceled: stopping simulation without homing')
            now = SimulationManager.get_simulation_time()
            if monitor_objects is not None and now - last_guard_time >= .033:
                actual = robot.get_dof_positions().numpy()[0]
                q = {s: actual[indices[s]] for s in SIDES}
                gaps = {s: float(np.clip(actual[fingers[s][0]] - actual[fingers[s][1]], 0, .10)) for s in SIDES}
                states = [state_of(q, gaps)]
                if moveit is not None:
                    moveit.request('state', positions=[*q['left'].tolist(), *q['right'].tolist(),
                        *actual[fingers['left']].tolist(), *actual[fingers['right']].tolist()])
                if predict is not None:
                    states.append(predict(now + .10))
                result = query_clearance(arms["right"], states, monitor_objects, margin=.002)
                runtime_checks += result["samples"]
                runtime_min = min(runtime_min, result["closest"]["distance_m"])
                runtime_inter_arm_min = min(runtime_inter_arm_min, result["inter_arm_distance_m"])
                report.update(runtime_collision_checks=runtime_checks,runtime_min_clearance_m=runtime_min,
                              runtime_min_inter_arm_distance_m=runtime_inter_arm_min)
                if video is not None:
                    video.guard_status = runtime_min
                if not result["safe"]:
                    log("collision_stop", phase=phase, **result)
                    raise RuntimeError(f"Runtime collision guard stopped {phase}: {result['violations']}")
                last_guard_time = now
            robot.set_dof_position_targets(command)
            app.update()
            if video is not None:
                video.capture(SimulationManager.get_simulation_time(), phase, overview, head)
            if not app.is_running():
                raise RuntimeError("Simulation closed")

    def capture(label):
        for stream, name in ((head, "head"), (overview, "overview")):
            data, _ = stream.get_data("rgb")
            Image.fromarray(data.numpy()[..., :3]).save(output / f"{name}_{label}.png")

    step(100)
    rgb, _ = head.get_data("rgb")
    depth, _ = head.get_data("distance_to_image_plane")
    np.savez_compressed(output / "observation.npz", rgb=rgb.numpy(), depth=depth.numpy(), intrinsics=intrinsics, world_from_optical=optical)
    detected = {}
    report["detections"] = {}
    for side, color in (("left", "blue"), ("right", "red")):
        found = detect_color_cube(rgb.numpy(), depth.numpy(), intrinsics, optical, .10, .035, color)
        detected[side] = found.position
        truth = cubes[side].get_world_poses()[0].numpy()[0]
        report["detections"][side] = {"color": color, "position": found.position.tolist(),
                                    "ground_truth": truth.tolist(), "error_m": float(np.linalg.norm(found.position - truth))}
    log("detected_both", **report["detections"])
    capture("start")
    video = ReviewVideo(output / "t701_dual_pick_place.mp4", trial_label=args.trial_label)
    video.dual = True
    video.planner_label = ('cuMotion DIRECT' if args.planner=='direct' else 'MoveIt2 '+args.planning_pipeline.upper()) if moveit is not None else None
    video.dual_localization = detected
    phase = "both objects detected"
    step(60)
    segments, checks = build_plan(arms, initial_q, detected, places,
        lambda name, check: log("preflight", phase=name, **check),
        path_planner=moveit.plan_paths if moveit is not None else None,obstacles=obstacles)
    if moveit is not None:
        (output / ('direct_plans.json' if args.planner=='direct' else 'moveit_plans.json')).write_text(json.dumps(moveit.plans))
        report['moveit'] = {'pipeline': args.planning_pipeline,
            'plugin': moveit.metadata['pipelines'][args.planning_pipeline]['plugin'],
            'planner_id': moveit.metadata['pipelines'][args.planning_pipeline].get('planner_id', ''), 'group': 'both_arms',
            'successful_plans': sum(len(p['plans']) for p in moveit.plans),
            'planning_time_s': sum(s['planning_time_s'] for p in moveit.plans for s in p['plans']),
            'service_wall_time_s': sum(s['service_wall_time_s'] for p in moveit.plans for s in p['plans']),
            'executed_path_source': 'MoveIt GetMotionPlan response; no local planner fallback'}
    report["preflight"] = checks
    (output / "preflight.json").write_text(json.dumps(checks, indent=2))
    report["arms"] = {s: {"lifted": False, "placed": False} for s in SIDES}
    for segment_index, segment in enumerate(segments):
        phase = segment.phase + " / " + segment.schedule
        monitor_objects = segment.objects
        started = SimulationManager.get_simulation_time()
        predict = lambda now: segment.state(np.clip((now - started) / segment.seconds, 0, 1))
        while True:
            alpha = min(1., (SimulationManager.get_simulation_time() - started) / segment.seconds)
            set_command(segment.state(alpha))
            step()
            trace.append([SimulationManager.get_simulation_time(), *command.tolist()])
            if alpha >= 1.:
                break
        predict = None
        step(20)
        positions = {s: cubes[s].get_world_poses()[0].numpy()[0].tolist() for s in SIDES}
        log("phase_complete", phase=segment.phase, schedule=segment.schedule, cube_positions=positions)
        capture(segment.phase)
        if segment.phase == "lift" and (segment_index == len(segments) - 1 or segments[segment_index + 1].phase != "lift"):
            for side in SIDES:
                report["arms"][side]["lifted"] = bool(positions[side][2] > .1775)
            if not all(report["arms"][s]["lifted"] for s in SIDES):
                raise RuntimeError("At least one cube failed to lift")
    # Released objects settle on the tabletop; monitor robot/robot and robot/table.
    monitor_objects = list(obstacles)
    phase = "both placed successfully"
    step(90)
    for side in SIDES:
        final = cubes[side].get_world_poses()[0].numpy()[0]
        report["arms"][side].update(final_position=final.tolist(), target=places[side].tolist(),
            placed=bool(np.linalg.norm(final[:2] - places[side][:2]) < .035 and abs(final[2] - .1175) < .01))
    if not all(report["arms"][s]["placed"] for s in SIDES):
        raise RuntimeError("At least one cube missed its designated zone")
    step(60)
    video.close()
    report.update(status="passed", video=str(video.path), video_frames=video.frames, video_fps=video.fps,
                  runtime_collision_checks=runtime_checks, runtime_min_clearance_m=runtime_min,
                  runtime_min_inter_arm_distance_m=runtime_inter_arm_min,
                  sdk={s: {"metadata": arms[s].metadata, "rpc": arms[s].statistics} for s in SIDES},
                  collision_policy={"planning_margin_m": .004, "runtime_margin_m": .002, "lookahead_s": .10,
                                    "objects_padding_per_side_m": .015, "self_collision_physics": True,
                                    "geometry": "per-link convex hulls from all STL collision meshes, including fingers",
                                    "excluded_pairs": arms["right"].metadata["collision"]["excluded_pairs"],
                                    "active_robot_pairs": arms["right"].metadata["collision"]["active_robot_pairs"]})
    video_path = video.path
    video = None
    np.savez_compressed(output / "joint_targets.npz", trace=np.asarray(trace), dof_names=np.array(robot.dof_names))
    capture("final")
    stage.Export(str(output / "scene.usda"))
    log("complete", video=str(video_path), arms=report["arms"], runtime_collision_checks=runtime_checks)
    timeline.stop()


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception as exc:
        code = 1
        report.update(status="failed", error=str(exc))
        log("failed", error=str(exc))
        traceback.print_exc()
    finally:
        if video is not None:
            video.close()
            report.update(video=str(video.path),video_frames=video.frames,video_fps=video.fps)
        if moveit is not None:
            (output/('direct_plans.json' if args.planner=='direct' else 'moveit_plans.json')).write_text(json.dumps(moveit.plans))
            calls=[s for p in moveit.plans for s in p['plans']]
            report['moveit']={'pipeline':args.planning_pipeline,
                'plugin':moveit.metadata['pipelines'][args.planning_pipeline]['plugin'],
                'group':'both_arms','successful_plans':sum(s['error_code']==1 for s in calls),
                'attempted_plans':len(calls),'failed_plans':sum(s['error_code']!=1 for s in calls),
                'planning_time_s':sum(s['planning_time_s'] for s in calls),
                'service_wall_time_s':sum(s['service_wall_time_s'] for s in calls),
                'phase_request_wall_time_s':sum(p['request_wall_time_s'] for p in moveit.plans),
                'executed_path_source':'MoveIt GetMotionPlan response; no local planner fallback'}
            if args.planner=='direct':
                (output/'direct_plans.json').write_text(json.dumps(moveit.plans))
                (output/'attachments.json').write_text(json.dumps(moveit.scene_events,indent=2))
                report['direct']=report.pop('moveit')
                report['direct']['executed_path_source']='In-process cuMotion output; original mesh Coal validation; no ROS or MoveIt call'
                report['direct']['mesh_samples']=sum(p.get('mesh_samples',0) for p in moveit.plans)
        report['sdk']={s:{'metadata':arm.metadata,'rpc':arm.statistics} for s,arm in arms.items()}
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for arm in arms.values():
            arm.close()
        if moveit is not None:
            moveit.close()
        app.close()
    sys.exit(code)
