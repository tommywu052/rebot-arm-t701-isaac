"""Record synchronized expert rollouts and evaluate GR00T in the same Isaac scene."""

import base64
import json
import shutil
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from t701_pick.dual_plan import (SIDES, SNACK_BOX_SIZE, SNACK_TABLE, TABLE, build_carry_plan, build_plan, build_release_plan,
                                placements, query_clearance, state_of)
from t701_pick.gr00t_spec import EVAL_SEED, EXECUTION_HORIZON, FPS, HEAD_CAMERAS, HEIGHT, JOINT_NAMES, MAX_POLICY_STEPS, TASK, WIDTH


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2), encoding="utf-8")
    temporary.replace(path)


class CollisionGuardStop(RuntimeError):
    pass


class EpisodeVideo:
    def __init__(self, folder, cameras):
        self.folder = folder
        self.states = []
        self.actions = []
        self.encoders = {}
        executable = shutil.which("ffmpeg")
        if not executable:
            raise RuntimeError("FFmpeg is required for GR00T video capture")
        try:
            for camera in cameras:
                path = folder / f"{camera}.partial.mp4"
                self.encoders[camera] = subprocess.Popen(
                    [executable, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                     "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
                     "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast",
                     "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                    stdin=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except BaseException:
            self.close()
            raise

    def append(self, images, state, action):
        for camera, frame in images.items():
            self.encoders[camera].stdin.write(frame.tobytes())
        self.states.append(state)
        self.actions.append(action)

    def finish(self):
        for encoder in self.encoders.values():
            encoder.stdin.close()
        for camera, encoder in self.encoders.items():
            if encoder.wait(timeout=60) != 0 or not self.states:
                raise RuntimeError(f"FFmpeg did not produce the {camera} video")
        np.savez_compressed(self.folder / "trajectory.npz",
                            state=np.asarray(self.states, dtype=np.float32),
                            action=np.asarray(self.actions, dtype=np.float32),
                            joint_names=JOINT_NAMES, fps=FPS)
        for camera in self.encoders:
            (self.folder / f"{camera}.partial.mp4").replace(self.folder / f"{camera}.mp4")

    def close(self):
        for camera, encoder in self.encoders.items():
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait(timeout=10)
            if not encoder.stdin.closed:
                try:
                    encoder.stdin.close()
                except BrokenPipeError:
                    pass
            for attempt in range(5):
                try:
                    (self.folder / f"{camera}.partial.mp4").unlink(missing_ok=True)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(.2)


class PolicyClient:
    def __init__(self, port, cameras):
        self.base_url = f"http://127.0.0.1:{port}"
        with urlopen(self.base_url + "/health", timeout=5) as response:
            self.metadata = json.load(response)
        if tuple(self.metadata.get("cameras", HEAD_CAMERAS)) != tuple(cameras):
            raise ValueError("Policy checkpoint and Isaac Sim camera layouts differ")

    def request(self, path, payload):
        request = Request(self.base_url + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=60) as response:
                return json.load(response)
        except (TimeoutError, ConnectionError) as error:
            # Retry from the episode reset since the server may already have applied the request.
            raise URLError(error) from error

    def predict(self, images, state):
        encoded = {key: base64.b64encode(image).decode("ascii") for key, image in images.items()}
        payload = {"state": state.tolist(), "task": TASK}
        if tuple(images) == HEAD_CAMERAS:
            payload["rgb"] = encoded["head"]
        else:
            payload["images"] = encoded
        chunk = np.asarray(self.request("/action", payload)["action"], dtype=np.float32)
        if chunk.ndim != 2 or chunk.shape[1] != len(JOINT_NAMES) or len(chunk) < EXECUTION_HORIZON or not np.isfinite(chunk).all():
            raise RuntimeError(f"Invalid GR00T action chunk with shape {chunk.shape}")
        return chunk[:EXECUTION_HORIZON]


def run_batch(args, output, app, simulation, arms, planner, cubes, places, head, intrinsics,
              optical, robot, indices, fingers, initial_q, command, set_command, wrists, *, reset_clutter=None):
    from t701_pick.gr00t_spec import SNACK_TASK

    snack_boxes = reset_clutter is not None
    task = SNACK_TASK if snack_boxes else TASK
    table = SNACK_TABLE if snack_boxes else TABLE
    object_size = SNACK_BOX_SIZE if snack_boxes else None
    object_height = SNACK_BOX_SIZE[2] if snack_boxes else .035
    lift_threshold = .176 if snack_boxes else .1775
    mode = args.gr00t_mode
    dagger = mode == "dagger"
    correction_type = args.dagger_correction if dagger else None
    early_carry = correction_type == "carry-early"
    if early_carry:
        from t701_pick.early_carry import CarryDeviation, CarryReference
        carry_reference = CarryReference(args.dagger_carry_reference)
    after_timeout = correction_type in ("failed-rollout", "carry-timeout")
    release_risk_mode = (args.dagger_release_contact_risk or "observe") if correction_type == "release" else None
    audit_seeds = args.dagger_audit_seed
    audit = bool(audit_seeds)
    replay = mode == "replay"
    collecting = mode in ("collect", "dagger")
    limit = (args.max_attempts or args.episodes * 3) if collecting else args.episodes
    if audit:
        if len(set(audit_seeds)) != len(audit_seeds) or any(not 0 <= seed < EVAL_SEED for seed in audit_seeds):
            raise ValueError("A DAgger audit requires distinct seeds from the training range")
        limit = len(audit_seeds)
    requested = limit if audit else args.episodes
    cameras = {"head": head, **wrists}
    policy = PolicyClient(args.policy_port, cameras) if mode in ("policy", "dagger") else None
    guard_mode = args.policy_collision_guard if policy else "observe" if replay else "enforce"
    policy_budget = args.policy_max_steps if policy else None
    initial = command.copy()
    lower = np.concatenate([arms[s].lower for s in SIDES] + [[.027, .027]])
    upper = np.concatenate([arms[s].upper for s in SIDES] + [[.075, .075]])
    successful = attempted = 0
    reports = []
    next_seed = args.seed
    recorded = []
    if replay:
        for source in args.replay_source:
            summary = json.loads((source / "collection.json").read_text(encoding="utf-8"))
            if summary["mode"] not in ("collect", "dagger") or summary["status"] != "passed":
                raise ValueError(f"Replay requires a completed collection: {source}")
            recorded.extend((source, row) for row in summary["episodes"] if row["passed"])
        recorded = recorded[args.replay_offset:args.replay_offset + limit]
        seeds = {row["seed"] for _, row in recorded}
        if len(seeds) != limit or any(seed >= EVAL_SEED for seed in seeds):
            raise ValueError("Replay requires distinct training episodes for the requested count")
    if collecting and not audit and next_seed + limit > EVAL_SEED:
        raise ValueError("Collection seed range overlaps the reserved evaluation range")

    def vector(positions):
        return np.concatenate([positions[indices[s]] for s in SIDES] +
                              [[positions[fingers[s][0]] - positions[fingers[s][1]] for s in SIDES]])

    def set_vector(action):
        set_command(state_of(dict(zip(SIDES, (action[:7], action[7:14]))),
                             dict(zip(SIDES, action[14:]))))

    def current_rgb(camera=head):
        frame, _ = camera.get_data("rgb")
        if frame is None:
            raise RuntimeError("Isaac RTX camera returned no rendered RGB frame")
        rgb = frame.numpy()[..., :3]
        if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
            raise RuntimeError(f"Unexpected camera output {rgb.shape} / {rgb.dtype}")
        return np.ascontiguousarray(rgb)

    def current_images():
        return {name: current_rgb(camera) for name, camera in cameras.items()}

    def update():
        if (output / "cancel.request").exists() or not app.is_running():
            raise InterruptedError("Simulation stopped")
        robot.set_dof_position_targets(command)
        app.update()

    def simulate(seed, folder, result, reference):
        recovery_type = "carry" if early_carry else correction_type
        carry_monitor = CarryDeviation(carry_reference) if early_carry else None
        command[:] = initial
        robot.reset_to_default_state()
        spawn = placements(seed, snack_boxes=snack_boxes)
        clutter = reset_clutter(seed) if snack_boxes else []
        for side in SIDES:
            cubes[side].set_world_poses(positions=[spawn[side]], orientations=[[1., 0., 0., 0.]])
            cubes[side].set_velocities(linear_velocities=[[0., 0., 0.]], angular_velocities=[[0., 0., 0.]])
        for _ in range(24):
            update()
        result["spawn_m"] = spawn
        if snack_boxes:
            result.update(scene="snack-boxes", clutter=clutter, table=table,
                          carton_size_m=object_size, targets_m={s: places[s].tolist() for s in SIDES})
        planning_started = time.perf_counter()
        result["camera_hz"] = FPS
        if policy is not None:
            policy.request("/reset", {"seed": seed})
        segments = []
        if planner is not None:
            planner.plans.clear()
            planner.scene_events.clear()
        if planner is not None and policy is None:
            from t701_pick.perception import detect_color_cube, locate_snack_carton

            depth, _ = head.get_data("distance_to_image_plane")
            depth_image = depth.numpy()
            if snack_boxes:
                detected = {s: locate_snack_carton(depth_image, intrinsics, optical, s, object_size) for s in SIDES}
                result["detected_m"] = {s: detected[s].tolist() for s in SIDES}
            else:
                rgb = current_rgb()
                detected = {s: detect_color_cube(rgb, depth_image, intrinsics, optical, .10, object_height, color).position
                            for s, color in zip(SIDES, ("blue", "red"))}
            segments, _ = build_plan(arms, initial_q, detected, places, path_planner=planner.plan_paths,
                                     obstacles=clutter, table=table, object_size=object_size)
        result["planning_s"] = time.perf_counter() - planning_started
        result["cuMotion_calls"] = sum(len(entry["plans"]) for entry in planner.plans) if planner else 0
        result["arms"] = {s: {"lifted": False} for s in SIDES}
        result["guard_checks"] = 0
        result["guard_warnings"] = 0
        result["clipped_actions"] = 0
        started = simulation.get_simulation_time()
        recorder = None if dagger or replay else EpisodeVideo(folder, cameras)
        frames = 0
        max_height = dict.fromkeys(SIDES, 0.)
        recovery_height = dict.fromkeys(SIDES, 0.)
        policy_prefix = []

        def on_target(side, position):
            xy_error = np.linalg.norm(position[:2] - places[side][:2])
            return bool(xy_error < .035 and abs(position[2] - places[side][2]) < .01)

        def release_zone(side, position):
            return (np.linalg.norm(position[:2] - places[side][:2]) < .030
                    and places[side][2] - .005 < position[2] < places[side][2] + .0275)

        def score_arms():
            for side in SIDES:
                position, rotation = cubes[side].get_world_poses()
                final = position.numpy()[0]
                xy_error = float(np.linalg.norm(final[:2] - places[side][:2]))
                placed = on_target(side, final)
                if placed and snack_boxes:
                    from scipy.spatial.transform import Rotation

                    wxyz = rotation.numpy()[0]
                    matrix = Rotation.from_quat(wxyz[[1, 2, 3, 0]]).as_matrix()
                    extent = np.abs(matrix[:2]) @ (np.asarray(object_size) / 2)
                    placed = bool(abs(matrix[2, 2]) > .95 and
                                  np.all(np.abs(final[:2] - places[side][:2]) + extent <= [.061, .045]))
                result["arms"][side].update(
                    lifted=max_height[side] > lift_threshold, max_height_m=max_height[side],
                    final_position_m=final.tolist(), placement_error_xy_m=xy_error,
                    placed=placed,
                )

        audit_recorder = None
        try:
            if audit or after_timeout or early_carry:
                prefix_folder = folder / "policy-prefix"
                prefix_folder.mkdir(exist_ok=True)
                audit_recorder = EpisodeVideo(prefix_folder, cameras)

            def apply(action, objects=(), predicted=None):
                nonlocal frames
                actual = robot.get_dof_positions().numpy()[0]
                video = recorder if recorder is not None else audit_recorder
                if video is not None:
                    images = {name: current_rgb(cameras[name]) for name in video.encoders}
                    video.append(images, vector(actual), action)
                set_vector(action)
                target_time = started + (frames + 1) / FPS
                margin = .001 if recovery_type == "release" and recorder is not None else .002
                for _ in range(12):
                    if not replay:
                        q = {s: actual[indices[s]] for s in SIDES}
                        gaps = {s: float(np.clip(actual[fingers[s][0]] - actual[fingers[s][1]], 0, .10))
                                for s in SIDES}
                        check = query_clearance(arms["right"], [state_of(q, gaps), predicted] if predicted
                                                else [state_of(q, gaps)], objects, margin=margin, table=table)
                        result["guard_checks"] += check["samples"]
                        if not check["safe"]:
                            warning = {"time_s": simulation.get_simulation_time() - started, "margin_m": margin,
                                       "sample": "measured" if check["first_unsafe_sample"] == 0 else "predicted",
                                       "violations": check["violations"]}
                            result["guard_warnings"] += 1
                            result.setdefault("first_guard_warning", warning)
                            if guard_mode == "enforce" and (not dagger or recorder is not None):
                                result["guard_stop"] = warning
                                raise CollisionGuardStop(f"Collision guard stopped rollout: {check['violations']}")
                    update()
                    for side in SIDES:
                        height = float(cubes[side].get_world_poses()[0].numpy()[0, 2])
                        max_height[side] = max(max_height[side], height)
                        if dagger and recorder is not None:
                            recovery_height[side] = max(recovery_height[side], height)
                    now = simulation.get_simulation_time()
                    if now >= target_time - .0001:
                        if now > target_time + .009:
                            raise RuntimeError(f"Simulation missed a {FPS} Hz sample: {now - target_time:.4f}s")
                        break
                    if not replay:
                        actual = robot.get_dof_positions().numpy()[0]
                else:
                    raise RuntimeError("Simulation clock did not advance at the expected rate")
                frames += 1

            def execute_expert(expert_segments):
                for segment in expert_segments:
                    if recovery_type == "carry" and segment.phase == "recover_release":
                        points = {s: cubes[s].get_world_poses()[0].numpy()[0] for s in SIDES}
                        result["carry_before_release"] = {
                            "cube_m": {s: point.tolist() for s, point in points.items()},
                            "both_over_targets": all(np.linalg.norm(point[:2] - places[s][:2]) < .035
                                                     and -.010 < point[2] - places[s][2] < .0275
                                                     for s, point in points.items()),
                        }
                    motion_frames = round(segment.seconds * FPS)
                    for i in range(motion_frames + 3):
                        t = min((i + 1) / motion_frames, 1.)
                        set_command(segment.state(t))
                        apply(vector(command), segment.objects,
                              segment.state(min(t + .10 / segment.seconds, 1.)))
                for _ in range(12):
                    apply(vector(command))

            def takeover(reason):
                nonlocal recorder, frames, started
                measured = robot.get_dof_positions().numpy()[0]
                current = {s: cubes[s].get_world_poses()[0].numpy()[0].copy() for s in SIDES}
                if recovery_type == "release":
                    if not all(release_zone(side, point) for side, point in current.items()):
                        return False
                elif recovery_type == "grasp" and any(abs(point[2] - places[side][2]) > .012 or on_target(side, point)
                                                      for side, point in current.items()):
                    return False
                q = {s: measured[indices[s]] for s in SIDES}
                gaps = dict(zip(SIDES, map(float, vector(measured)[14:])))
                margin = .002 if recovery_type == "release" else .004
                if not query_clearance(arms["right"], [state_of(q, gaps)], margin=margin)["safe"]:
                    return False
                takeover_frame = frames
                planning_begin = time.perf_counter()
                try:
                    if recovery_type == "release":
                        ready_q = {s: initial[indices[s]] for s in SIDES} if args.dagger_retreat_to_ready else None
                        correction = build_release_plan(arms, q, gaps, current, places, planner.plan_paths,
                                                        ready_q=ready_q, allow_lifted_release=args.dagger_lift_on_release)
                    elif recovery_type == "carry":
                        correction = build_carry_plan(arms, q, gaps, current, places, planner.plan_paths,
                                                      {s: initial[indices[s]] for s in SIDES})
                    else:
                        correction, _ = build_plan(arms, q, current, places, path_planner=planner.plan_paths,
                                                   recovery_openings=gaps)
                except (RuntimeError, ValueError) as error:
                    result.setdefault("takeover_failures", []).append({"frame": frames, "reason": reason,
                                                                        "error": str(error)})
                    return False
                result["planning_s"] += time.perf_counter() - planning_begin
                result["takeover"] = {"policy_frames": takeover_frame, "reason": reason,
                                      "correction": recovery_type,
                                      "state": vector(measured).tolist(), "cube_m": {s: p.tolist() for s, p in current.items()}}
                if recovery_type == "carry":
                    result["takeover"]["joint_limit_projection_rad"] = {
                        s: float(np.max(np.abs(correction[0].paths[s][0] - q[s]))) for s in SIDES
                    }
                if args.dagger_retreat_to_ready and recovery_type == "release":
                    result["takeover"]["withdrawal"] = correction[-1].phase
                if args.dagger_lift_on_release and recovery_type == "release":
                    result["takeover"]["opening_motion"] = correction[0].phase
                frames = 0
                started = simulation.get_simulation_time()
                recorder = EpisodeVideo(folder, cameras)
                execute_expert(correction)
                return True

            if replay:
                source, entry = reference
                ref_folder = source / folder.name
                with np.load(ref_folder / "trajectory.npz", allow_pickle=False) as data:
                    ref_state, ref_action = data["state"], data["action"]
                expected = (entry["frames"], len(JOINT_NAMES))
                if any(array.shape != expected or not np.isfinite(array).all() for array in (ref_state, ref_action)):
                    raise ValueError("Invalid reference trajectory for replay")
                takeover_cube_delta = 0.
                before_alignment = None
                if entry["mode"] == "dagger":
                    prefix = np.load(ref_folder / "policy_prefix.npy", allow_pickle=False)
                    if (prefix.shape != (entry["takeover"]["policy_frames"], len(JOINT_NAMES))
                            or not np.isfinite(prefix).all()):
                        raise ValueError("Invalid DAgger replay prefix")
                    for action in prefix:
                        apply(action)
                    takeover_positions = entry["takeover"]["cube_m"]

                    def takeover_delta():
                        return max(float(np.linalg.norm(cubes[s].get_world_poses()[0].numpy()[0] - takeover_positions[s]))
                                   for s in SIDES)

                    takeover_cube_delta = takeover_delta()
                    if args.replay_align_takeover and takeover_cube_delta > .005:
                        before_alignment = takeover_cube_delta
                        set_vector(ref_state[0])
                        robot.set_dof_positions(command)
                        robot.set_dof_velocities(np.zeros_like(command))
                        for side in SIDES:
                            cubes[side].set_world_poses(positions=[takeover_positions[side]])
                            cubes[side].set_velocities(linear_velocities=[[0., 0., 0.]], angular_velocities=[[0., 0., 0.]])
                        # Render the measured intervention pose before recording the wrist views.
                        refresh_until = simulation.get_simulation_time() + 1 / FPS
                        for _ in range(12):
                            update()
                            if simulation.get_simulation_time() >= refresh_until - .0001:
                                break
                        else:
                            raise RuntimeError("Simulation clock did not advance after camera replay alignment")
                        takeover_cube_delta = takeover_delta()
                frames = 0
                started = simulation.get_simulation_time()
                recorder = EpisodeVideo(folder, wrists)
                for action in ref_action:
                    apply(action)
                difference = np.abs(np.asarray(recorder.states) - ref_state)
                result["replay"] = {"source": str(source), "mode": entry["mode"],
                                    "joint_p99_rad": float(np.quantile(difference[:, :14], .99)),
                                    "gripper_p99_m": float(np.quantile(difference[:, 14:], .99)),
                                    "takeover_cube_delta_m": takeover_cube_delta}
                if before_alignment is not None:
                    result["replay"]["pre_alignment_cube_delta_m"] = before_alignment
            elif policy is None:
                execute_expert(segments)
            else:
                settled_chunks = 0
                closed_on_target = 0
                approaching_release = False
                last_probe = -FPS
                last_release_risk = -FPS
                # Vary the no-progress deadline to collect recoveries from different policy states.
                progress_deadline = int(np.random.default_rng(seed ^ 0xDA66E2).uniform(6, 10) * FPS)
                for _ in range(policy_budget // EXECUTION_HORIZON):
                    observations = vector(robot.get_dof_positions().numpy()[0])
                    if not np.isfinite(observations).all():
                        raise RuntimeError("PhysX joint state became non-finite")
                    if early_carry:
                        held = np.stack([cubes[s].get_world_poses()[0].numpy()[0] for s in SIDES])
                        evidence = carry_monitor.observe(observations, held, np.stack([places[s] for s in SIDES]),
                                                         all(max_height[s] > .1775 for s in SIDES))
                        if evidence:
                            result.setdefault("first_carry_deviation_frame", frames)
                        if frames > result.get("first_carry_deviation_frame", frames) + 3 * EXECUTION_HORIZON:
                            break
                        if evidence and frames >= last_probe + EXECUTION_HORIZON * 2:
                            last_probe = frames
                            if takeover("early_carry_deviation"):
                                result["takeover"]["evidence"] = evidence
                                break
                    corrected = False
                    for proposed in policy.predict(current_images(), observations):
                        action = np.clip(proposed, lower, upper)
                        result["clipped_actions"] += int(np.any(action != proposed))
                        predicted = state_of(dict(zip(SIDES, (action[:7], action[7:14]))),
                                             dict(zip(SIDES, map(float, action[14:]))))
                        if dagger and not after_timeout and not early_carry and frames >= FPS and frames >= last_probe + FPS:
                            reason = None
                            if correction_type == "release":
                                if closed_on_target >= 2 * FPS:
                                    reason = "release_stall"
                                elif approaching_release and frames >= last_release_risk + FPS:
                                    clearance = query_clearance(arms["right"], [predicted], margin=.006)
                                    if not clearance["safe"]:
                                        last_release_risk = frames
                                        result.setdefault("release_contact_risk_observations", []).append(
                                            {"policy_frame": frames, "margin_m": .006,
                                             "violations": clearance["violations"]})
                                        if release_risk_mode == "takeover":
                                            reason = "release_contact_risk"
                            elif not query_clearance(arms["right"], [predicted], margin=.012)["safe"]:
                                reason = "collision_risk"
                            elif frames >= progress_deadline and any(height <= .1775 for height in max_height.values()):
                                reason = "no_progress"
                            if reason:
                                last_probe = frames
                                corrected = takeover(reason)
                                if corrected:
                                    break
                        apply(action, predicted=predicted)
                        if dagger:
                            policy_prefix.append(action)
                        if correction_type == "release":
                            positions = {s: cubes[s].get_world_poses()[0].numpy()[0] for s in SIDES}
                            both_placed = all(on_target(side, point) for side, point in positions.items())
                            openings = vector(robot.get_dof_positions().numpy()[0])[14:]
                            gripper_closed = np.any(openings <= .045)
                            closed_on_target = closed_on_target + 1 if both_placed and gripper_closed else 0
                            approaching_release = gripper_closed and all(
                                release_zone(side, point) and max_height[side] > .1775 for side, point in positions.items())
                    if corrected:
                        break
                    if dagger or policy_budget > MAX_POLICY_STEPS:
                        score_arms()
                        openings = vector(robot.get_dof_positions().numpy()[0])[14:]
                        settled = np.all(openings > .045) and all(
                            arm["lifted"] and arm["placed"] for arm in result["arms"].values()
                        )
                        settled_chunks = settled_chunks + 1 if settled else 0
                        if settled_chunks * EXECUTION_HORIZON / FPS >= 1.0:
                            result["completion_time_s"] = frames / FPS
                            break
                if after_timeout:
                    score_arms()
                    result["autonomous_passed"] = "completion_time_s" in result
                    openings = vector(robot.get_dof_positions().numpy()[0])[14:]
                    result["unassisted"] = {"frames": frames, "arms": {s: dict(result["arms"][s]) for s in SIDES},
                                            "openings_m": openings.tolist()}
                    if correction_type == "carry-timeout":
                        result["unassisted"]["state"] = vector(robot.get_dof_positions().numpy()[0]).tolist()
                    if not result["autonomous_passed"] and frames == policy_budget:
                        both_placed = all(arm["placed"] for arm in result["arms"].values())
                        carry_only = correction_type == "carry-timeout"
                        if not carry_only and both_placed and min(openings) <= .045:
                            recovery_type = "release"
                            takeover("release_timeout")
                        elif max(openings) <= .045 and all(
                                result["arms"][s]["final_position_m"][2] > .1575
                                and (not carry_only or result["arms"][s]["lifted"]) for s in SIDES):
                            recovery_type = "carry"
                            takeover("carry_timeout")
                        elif not carry_only and not both_placed:
                            recovery_type = "grasp"
                            takeover("pick_place_timeout")
            result["frames"] = frames
            score_arms()
            passed = all(arm["lifted"] and arm["placed"] for arm in result["arms"].values())
            if replay:
                gripper_tolerance = .004
                if before_alignment is not None:
                    final_cube_delta = max(float(np.linalg.norm(
                        np.asarray(result["arms"][s]["final_position_m"]) - entry["arms"][s]["final_position_m"]))
                                           for s in SIDES)
                    result["replay"]["final_cube_delta_m"] = final_cube_delta
                    # Contact deformation can shift finger travel after restoring a recorded cube pose.
                    if final_cube_delta <= .005:
                        gripper_tolerance = .007
                result["replay"]["gripper_tolerance_m"] = gripper_tolerance
                passed = (passed and result["replay"]["joint_p99_rad"] <= .025
                          and result["replay"]["gripper_p99_m"] <= gripper_tolerance and takeover_cube_delta <= .005)
            elif dagger:
                result["cuMotion_calls"] = sum(len(entry["plans"]) for entry in planner.plans)
                openings = vector(robot.get_dof_positions().numpy()[0])[14:]
                result["final_openings_m"] = openings.tolist()
                if audit:
                    result["autonomous_passed"] = bool(
                        "takeover" not in result and passed and "completion_time_s" in result
                    )
                lifted_during_correction = all(height > .1775 for height in recovery_height.values())
                passed = ("takeover" in result and passed and np.all(openings > .045)
                          and (recovery_type == "release" or lifted_during_correction) and result["cuMotion_calls"] > 0)
                if recovery_type == "carry":
                    passed = passed and result.get("carry_before_release", {}).get("both_over_targets", False)
            elif policy and policy_budget > MAX_POLICY_STEPS:
                result["final_openings_m"] = vector(robot.get_dof_positions().numpy()[0])[14:].tolist()
                passed = passed and "completion_time_s" in result
            if passed or not (collecting or replay):
                recorder.finish()
            if audit_recorder is not None:
                audit_recorder.finish()
            if replay and passed:
                shutil.copyfile(ref_folder / "head.mp4", folder / "head.mp4")
                shutil.copyfile(ref_folder / "trajectory.npz", folder / "trajectory.npz")
            if dagger and passed:
                # Replay the policy-controlled prefix when rendering the same episode from new cameras.
                np.save(folder / "policy_prefix.npy", np.asarray(policy_prefix, dtype=np.float32))
            return bool(passed)
        except (RuntimeError, ValueError) as error:
            if not (collecting or replay) and recorder.states and all(
                    not encoder.stdin.closed for encoder in recorder.encoders.values()):
                result["frames"] = len(recorder.states)
                result["last_recorded_action_blocked"] = isinstance(error, CollisionGuardStop)
                score_arms()
                recorder.finish()
            raise
        finally:
            if recorder is not None:
                recorder.close()
            if audit_recorder is not None:
                audit_recorder.close()

    while attempted < limit and (audit or successful < requested):
        reference = recorded[attempted] if replay else None
        seed = reference[1]["seed"] if replay else next_seed + attempted
        if audit:
            seed = audit_seeds[attempted]
        folder = output / f"seed-{seed:010d}"
        folder.mkdir(exist_ok=True)
        prior = folder / "result.json"
        result = None
        if prior.exists():
            result = json.loads(prior.read_text(encoding="utf-8"))
            if (result["mode"] != mode or result.get("policy") != (policy.metadata if policy else None)
                    or result.get("collision_guard", "enforce") != guard_mode
                    or tuple(result.get("cameras", HEAD_CAMERAS)) != tuple(cameras)
                    or (dagger and result.get("correction_type", "grasp") != correction_type)
                    or (result.get("ready_withdrawal_available") and not args.dagger_retreat_to_ready)
                    or (result.get("lifted_release_available") and not args.dagger_lift_on_release)
                    or (release_risk_mode and result.get("release_contact_risk_mode", "takeover") != release_risk_mode)
                    or result.get("dagger_audit", False) != audit
                    or (policy and result.get("policy_max_steps", MAX_POLICY_STEPS) != policy_budget)
                    or (result.get("scene", "cubes") == "snack-boxes") != snack_boxes):
                raise ValueError(f"Output directory was already used with a different rollout configuration: {folder}")
        retry_withdrawal = (dagger and not audit and args.dagger_retreat_to_ready and result is not None
                            and not result["passed"] and not result.get("ready_withdrawal_available")
                            and any(f["reason"] == "release_stall" for f in result.get("takeover_failures", ())))
        retry_opening = (dagger and not audit and args.dagger_lift_on_release and result is not None
                         and not result["passed"] and not result.get("lifted_release_available")
                         and any(f["reason"] == "release_stall" and f["error"].startswith("Corrective recover_release failed")
                                 for f in result.get("takeover_failures", ())))
        if retry_withdrawal or retry_opening:
            backup = folder / ("result-before-lifted-release.json" if retry_opening else "result-before-ready-withdrawal.json")
            if not backup.exists():
                shutil.copyfile(prior, backup)
        if result is None or retry_withdrawal or retry_opening or (replay and not result["passed"]):
            setup = {"seed": seed, "mode": mode, "policy": policy.metadata if policy else None,
                     "collision_guard": guard_mode}
            if snack_boxes:
                setup["scene"] = "snack-boxes"
            if tuple(cameras) != HEAD_CAMERAS:
                setup["cameras"] = list(cameras)
            if dagger:
                setup["correction_type"] = correction_type
                if args.dagger_retreat_to_ready:
                    setup["ready_withdrawal_available"] = True
                if args.dagger_lift_on_release:
                    setup["lifted_release_available"] = True
            if release_risk_mode:
                setup["release_contact_risk_mode"] = release_risk_mode
            if audit:
                setup["dagger_audit"] = True
            if policy:
                setup["policy_max_steps"] = policy_budget
            began = time.perf_counter()
            for retry in range(3 if policy else 1):
                result = setup.copy()
                try:
                    result["passed"] = simulate(seed, folder, result, reference)
                except HTTPError:
                    raise
                except URLError as exc:
                    if policy is None or retry == 2:
                        raise
                    print(f"Retrying seed {seed} after policy connection error: {exc}", flush=True)
                    time.sleep(1.)
                    continue
                except (InterruptedError, OSError):
                    raise
                except (RuntimeError, ValueError) as exc:
                    result.update(passed=False, error=str(exc))
                break
            if retry:
                result["transport_retries"] = retry
            result["wall_s"] = time.perf_counter() - began
            write_json(prior, result)
            print("T701_GR00T " + json.dumps(result), flush=True)
        attempted += 1
        successful += int(result["passed"])
        reports.append(result)
        coverage_done = successful == requested if (collecting or replay) and not audit else attempted == requested
        summary = {"status": "passed" if coverage_done else "running", "mode": mode,
                   "attempts": attempted, "successful": successful, "requested": requested,
                   "fps": FPS, "task": task, "planner": planner.metadata if planner is not None else None,
                   "collision_guard": guard_mode, "episodes": reports}
        if policy:
            summary["policy_max_steps"] = policy_budget
        if tuple(cameras) != HEAD_CAMERAS:
            summary["cameras"] = list(cameras)
        if dagger:
            summary["correction_type"] = correction_type
        if release_risk_mode:
            summary["release_contact_risk_mode"] = release_risk_mode
        if audit:
            summary["dagger_audit"] = True
            summary["autonomous_successes"] = sum(row.get("autonomous_passed", False) for row in reports)
        write_json(output / "collection.json", summary)
    if summary["status"] != "passed":
        summary["status"] = "failed"
        write_json(output / "collection.json", summary)
        raise RuntimeError(f"Only {successful} successful episodes from {attempted} attempts")
    return summary
