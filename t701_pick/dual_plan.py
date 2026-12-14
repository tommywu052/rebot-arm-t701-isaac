"""SDK-only dual-arm Cartesian paths with full-body collision scheduling."""
from dataclasses import dataclass
import numpy as np
from t701_pick.task import TOOL_DOWN

SIDES = ("left", "right")
TABLE = {"position": [.37, 0., .075], "size": [.40, 1., .05]}
SNACK_TABLE = {"position": [.47, 0., .075], "size": [.60, 1.24, .05]}
SNACK_BOX_SIZE = (.090, .0374, .032)
PHASES = ("approach", "descend", "close", "lift", "transfer", "lower", "release", "retreat")
DURATIONS = (2., 2., 1., 2., 2., 2., 1., 2.)


def placements(seed, *, snack_boxes=False):
    rng = np.random.default_rng(seed)
    if snack_boxes:
        return {side: [float(rng.uniform(.28, .39)), sign * float(rng.uniform(.19, .265)), .118]
                for side, sign in zip(SIDES, (1, -1))}
    return {"left": [float(rng.uniform(.26, .35)), float(rng.uniform(.21, .28)), .1195],
            "right": [float(rng.uniform(.26, .35)), -float(rng.uniform(.21, .28)), .1195]}


def snack_clutter(seed):
    rng = np.random.default_rng(seed ^ 0xC10BBE)
    return [{"name": f"{side}_clutter_cube",
             "position": [float(rng.uniform(.48, .68)), sign * float(rng.uniform(.20, .50)), .1175],
             "size": [.035] * 3}
            for side, sign in zip(SIDES, (1, -1))]


def state_of(q, gaps):
    return {side: np.asarray(q[side]).tolist() for side in SIDES} | {"openings": dict(gaps)}


def objects_for(detected, places, held, released, *, object_size=None):
    objects = [{"name": f"{side}_{'snack_box' if object_size else 'cube'}",
                "position": np.asarray(places[side] if released[side] else detected[side]).tolist(),
                "size": [.065] * 3, "allow_gripper": side, "held_by": side if held[side] else None}
               for side in SIDES]
    if object_size:
        for item in objects:
            item["physical_size"] = list(object_size)
            item["size"] = [length + .030 for length in object_size]
    return objects


def query_clearance(client, states, objects=(), margin=.004, *, table=TABLE):
    return client.request("collision", states=states, table=table, objects=list(objects), margin=margin)


@dataclass
class Segment:
    phase: str
    seconds: float
    paths: dict
    start_gaps: dict
    end_gaps: dict
    objects: list
    schedule: str = "synchronized"

    def state(self, alpha):
        joint_alpha=np.clip(alpha/.8,0,1) if self.schedule=='open_at_goal' else np.clip(alpha,0,1)
        finger_alpha=np.clip((alpha-.8)/.2,0,1) if self.schedule=='open_at_goal' else np.clip(alpha,0,1)
        q = {}
        for side in SIDES:
            path = self.paths[side]
            t = joint_alpha * (len(path) - 1)
            lower = min(int(t), len(path) - 2)
            fraction = t - lower
            q[side] = path[lower] + fraction * (path[lower + 1] - path[lower])
        gaps = {side: self.start_gaps[side] + finger_alpha * (self.end_gaps[side] - self.start_gaps[side]) for side in SIDES}
        return state_of(q, gaps)

    def dense_states(self):
        # Bound both arm joint increments and finger travel between checked states.
        if self.schedule=='open_at_goal':
            motion=Segment(self.phase,self.seconds,self.paths,self.start_gaps,self.start_gaps,self.objects)
            states=motion.dense_states()
            samples=max(1,int(np.ceil(max(abs(self.end_gaps[s]-self.start_gaps[s]) for s in SIDES)/.002)))
            states.extend(self.state(.8+.2*k/samples) for k in range(1,samples+1))
            return states
        states = [self.state(0.)]
        count = len(self.paths['left']) - 1
        for index in range(count):
            delta = max(np.max(np.abs(path[index + 1] - path[index])) for path in self.paths.values())
            finger_delta = max(abs(self.end_gaps[s] - self.start_gaps[s]) for s in SIDES) / count
            samples = max(1, int(np.ceil(delta / .003)), int(np.ceil(finger_delta / .002)))
            states.extend(self.state((index + local) / count) for local in np.linspace(0, 1, samples + 1)[1:])
        return states


def build_plan(arms, initial_q, detected, places, progress=None, path_planner=None, obstacles=(),
               recovery_openings=None, *, table=TABLE, object_size=None):
    for side in SIDES:
        p = np.asarray(detected[side])
        sign = 1 if side == "left" else -1
        x_bounds, y_bounds = ((.21, .43), (.12, .40)) if recovery_openings else ((.23, .39), (.17, .32))
        if object_size and not recovery_openings:
            x_bounds = (.26, .41)
        if not (x_bounds[0] <= p[0] <= x_bounds[1] and y_bounds[0] <= sign * p[1] <= y_bounds[1]):
            raise ValueError(f"{side} detection outside assigned tabletop workspace")
    q = {side: initial_q[side].copy() for side in SIDES}
    transforms = {side: arms[side].fk(q[side]) for side in SIDES}
    positions = {side: transforms[side][:3, 3] for side in SIDES}
    held, released = {side: False for side in SIDES}, {side: False for side in SIDES}
    gaps = {side: .075 for side in SIDES}
    grasp_gap = object_size[1] - .008 if object_size else .027
    segments, checks = [], []
    if recovery_openings is not None:
        from scipy.spatial.transform import Rotation, Slerp

        objects = objects_for(detected, places, held, released, object_size=object_size) + list(obstacles)
        still = {side: np.repeat(q[side][None], 2, axis=0) for side in SIDES}
        paths = path_planner("recover_open", still, recovery_openings, objects)
        segment = Segment("recover_open", .6, paths, recovery_openings, gaps, objects)
        if not query_clearance(arms["right"], segment.dense_states(), objects, table=table)["safe"]:
            raise RuntimeError("Opening the grippers at takeover is not collision-free")
        segments.append(segment)
        orientation = {side: Slerp([0, 1], Rotation.from_matrix([transforms[side][:3, :3], TOOL_DOWN]))
                       for side in SIDES}
    for index, (phase, seconds) in enumerate(zip(PHASES, DURATIONS)):
        paths, end_gaps = {}, {}
        for side in SIDES:
            grab = np.asarray(detected[side]) + [0, 0, .010]
            drop = np.asarray(places[side]) + [0, 0, .010]
            targets = (grab + [0, 0, .10], grab, grab, grab + [0, 0, .10],
                       drop + [0, 0, .10], drop, drop, drop + [0, 0, .10])
            target = targets[index]
            path = [q[side].copy()]
            for alpha in np.linspace(0, 1, 25)[1:]:
                rotation = orientation[side](alpha).as_matrix() if recovery_openings is not None and index == 0 else TOOL_DOWN
                next_q = arms[side].ik(positions[side] * (1 - alpha) + target * alpha, rotation, path[-1])
                if np.max(np.abs(next_q - path[-1])) > .15:
                    raise RuntimeError(f"{side} IK branch jump")
                path.append(next_q)
            paths[side] = np.array(path)
            end_gaps[side] = grasp_gap if phase in ("close", "lift", "transfer", "lower") else .075
        objects = objects_for(detected, places, held, released, object_size=object_size) + list(obstacles)
        if path_planner is not None:
            paths = path_planner(phase, paths, dict(gaps), objects)
        candidate = Segment(phase, seconds, paths, dict(gaps), end_gaps, objects)
        result = query_clearance(arms["right"], candidate.dense_states(), objects, table=table)
        checks.append({"phase": phase, "schedule": "synchronized", **result})
        if result["safe"]:
            segments.append(candidate)
        else:
            # Check both complete staggered schedules before selecting one.
            accepted = None
            for order in (("right", "left"), ("left", "right")):
                staged, staged_q, staged_gaps = [], {s: q[s].copy() for s in SIDES}, dict(gaps)
                valid = True
                for moving in order:
                    staged_paths = {s: paths[s] if s == moving else np.repeat(staged_q[s][None], len(paths[moving]), axis=0) for s in SIDES}
                    finish = {s: end_gaps[s] if s == moving else staged_gaps[s] for s in SIDES}
                    trial = Segment(phase, seconds, staged_paths, dict(staged_gaps), finish, objects, f"{moving}_first")
                    check = query_clearance(arms["right"], trial.dense_states(), objects, table=table)
                    checks.append({"phase": phase, "schedule": f"{moving}_staggered", **check})
                    if not check["safe"]:
                        valid = False
                        break
                    staged.append(trial)
                    staged_q[moving] = paths[moving][-1]
                    staged_gaps = finish
                if valid:
                    accepted = staged
                    break
            if accepted is None:
                raise RuntimeError(f"No collision-free schedule for {phase}: {result['violations']}")
            segments.extend(accepted)
        for side in SIDES:
            q[side] = paths[side][-1]
            positions[side] = arms[side].fk(q[side])[:3, 3]
            gaps[side] = end_gaps[side]
        if phase == "close":
            held = {s: True for s in SIDES}
        if phase == "release":
            held, released = {s: False for s in SIDES}, {s: True for s in SIDES}
        if progress:
            progress(phase, result)
    return segments, checks


def _recovery_segment(arms, path_planner, phase, seconds, waypoints, start_gaps, end_gaps, objects):
    paths = path_planner(phase, waypoints, start_gaps, objects)
    segment = Segment(phase, seconds, paths, start_gaps, end_gaps, objects)
    check = query_clearance(arms["right"], segment.dense_states(), objects, margin=.002)
    if not check["safe"]:
        raise RuntimeError(f"Corrective {phase} failed collision validation: {check['violations']}")
    return segment


def build_release_plan(arms, q, gaps, cubes, places, path_planner, *, ready_q=None, allow_lifted_release=False):
    """Open on the targets, then plan the withdrawal from the measured tool poses."""
    open_gaps = dict.fromkeys(SIDES, .075)
    objects = objects_for(cubes, places, dict.fromkeys(SIDES, False), dict.fromkeys(SIDES, False))
    stationary = {side: np.repeat(q[side][None], 2, axis=0) for side in SIDES}
    try:
        release = _recovery_segment(arms, path_planner, "recover_release", 1., stationary, gaps, open_gaps, objects)
    except RuntimeError:
        if not allow_lifted_release:
            raise
        paths = {}
        for side in SIDES:
            pose = arms[side].fk(q[side])
            raised = arms[side].ik(pose[:3, 3] + [0, 0, .003], pose[:3, :3], q[side])
            if np.max(np.abs(raised - q[side])) > .15:
                raise RuntimeError(f"{side} IK branch jump during corrective release")
            paths[side] = np.stack((q[side], raised))
        release = _recovery_segment(arms, path_planner, "recover_release_with_clearance", 1.,
                                    paths, gaps, open_gaps, objects)
        q = {s: release.paths[s][-1] for s in SIDES}

    def retreat_segment(phase, paths):
        return _recovery_segment(arms, path_planner, phase, 2., paths, open_gaps, open_gaps, objects)

    try:
        paths = {}
        for side in SIDES:
            pose = arms[side].fk(q[side])
            path = [q[side]]
            for height in np.linspace(0, .08, 21)[1:]:
                target = pose[:3, 3] + [0, 0, height]
                next_q = arms[side].ik(target, pose[:3, :3], path[-1])
                if np.max(np.abs(next_q - path[-1])) > .15:
                    raise RuntimeError(f"{side} IK branch jump during corrective withdrawal")
                path.append(next_q)
            paths[side] = np.asarray(path)
        retreat = retreat_segment("recover_retreat", paths)
    except (RuntimeError, ValueError):
        if ready_q is None:
            raise
        # Plan from the same open-gripper state to the checked start posture of the episode.
        paths = {side: np.stack((q[side], ready_q[side])) for side in SIDES}
        retreat = retreat_segment("recover_retreat_to_ready", paths)
    return [release, retreat]


def build_carry_plan(arms, q, gaps, cubes, places, path_planner, ready_q):
    """Finish a failed dual-arm carry from the two measured in-hand cube poses."""
    yes, no = dict.fromkeys(SIDES, True), dict.fromkeys(SIDES, False)
    payloads = objects_for(cubes, places, yes, no)
    resting = objects_for(cubes, places, no, yes)
    closed, opened = dict.fromkeys(SIDES, .027), dict.fromkeys(SIDES, .075)
    # PhysX can settle a few microradians beyond a commanded joint stop.
    # Keep the observed pose for FK, and send only in-limit targets to cuMotion.
    hold = {s: np.clip(q[s], arms[s].lower, arms[s].upper) for s in SIDES}
    projection = max(float(np.max(np.abs(hold[s] - q[s]))) for s in SIDES)
    if projection > .0005:
        raise ValueError(f"Measured carry posture exceeds a joint limit by {projection:g} rad")
    if projection:
        states = [state_of(q, gaps), state_of(hold, gaps)]
        convex = query_clearance(arms["right"], states, payloads, margin=.002)
        mesh = arms["right"].request("mesh_collision", states=states, table=TABLE, objects=payloads)
        if not convex["safe"] or not mesh["safe"]:
            raise RuntimeError("Carry handover failed collision validation at the measured joint stop")
    transfer_paths, lower_paths = {}, {}
    for side in SIDES:
        pose = arms[side].fk(q[side])
        offset = pose[:3, :3].T @ (cubes[side] - pose[:3, 3])
        if np.linalg.norm(offset) > .05 or gaps[side] > .045 or cubes[side][2] <= .1575:
            raise ValueError(f"{side} cube is not within the closed gripper above the table")
        # Preserve the observed grip offset as cuMotion brings the tool back to its downward pose.
        # Leave 7 mm for the held cube to settle after the fingers clear the tabletop.
        drop = np.asarray(places[side]) + [0, 0, .007] - TOOL_DOWN @ offset
        approach = drop + [0, 0, .10]
        above = arms[side].ik(approach, TOOL_DOWN, ready_q[side])
        transfer_paths[side] = np.stack((hold[side], above))
        path = [above]
        for alpha in np.linspace(0, 1, 25)[1:]:
            next_q = arms[side].ik(approach + alpha * (drop - approach), TOOL_DOWN, path[-1])
            if np.max(np.abs(next_q - path[-1])) > .15:
                raise RuntimeError(f"{side} IK branch jump during corrective lowering")
            path.append(next_q)
        lower_paths[side] = np.asarray(path)
    hold_paths = {s: np.stack((hold[s], hold[s])) for s in SIDES}
    release_paths = {s: np.repeat(lower_paths[s][-1:], 2, axis=0) for s in SIDES}
    retreat_paths = {s: np.stack((lower_paths[s][-1], ready_q[s])) for s in SIDES}
    return [
        _recovery_segment(arms, path_planner, "recover_hold", .4, hold_paths, gaps, closed, payloads),
        _recovery_segment(arms, path_planner, "recover_transfer", 2., transfer_paths, closed, closed, payloads),
        _recovery_segment(arms, path_planner, "recover_lower", 2., lower_paths, closed, closed, payloads),
        _recovery_segment(arms, path_planner, "recover_release", 1., release_paths, closed, opened, resting),
        _recovery_segment(arms, path_planner, "recover_retreat_to_ready", 2., retreat_paths, opened, opened, resting),
    ]
