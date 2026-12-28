"""Isaac-process side of the dual-carton task. No Kit, driver or network imports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np

from .model import OLD_NAMES, SIDES, Path as Proposal, flip_row, isaac_row, legacy, require
from .providers import foundation_pose, isaac_state, plan_cumotion

PHASES = ("approach", "descend", "close", "lift", "transfer", "lower", "release", "retreat")
TARGETS = {"oreo": "left", "chips": "right"}


def write_json(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False), encoding="utf8")
    # A Windows reader may briefly hold the old file open.
    for i in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 5:
                raise
            time.sleep(.01)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def validate_command(row, seq):
    """The original executor interpolates in the old Isaac coordinates. Check before each step."""
    v = tuple(row["left"]) + tuple(row["right"]) + tuple(row["openings"][s] for s in SIDES)
    proposal = Proposal("cumotion", seq, (flip_row(v),))
    return isaac_row(proposal.rows[0])


class IsaacCuMotion:
    """Route every original IK interval and payload through the shared planner provider."""
    def __init__(self, native):
        self.native = native
        self.phases = []

    def plan_paths(self, phase, paths, openings, objects):
        count = len(paths["left"])
        require(count >= 2 and count == len(paths["right"]), "unsynchronized IK waypoints")
        require(len(self.phases) < len(PHASES) and PHASES[len(self.phases)] == phase,
                "unexpected planning phase")
        # This is a planning anchor for the segment, never published as measured feedback.
        anchor = isaac_state(len(self.phases), {s:paths[s][0] for s in SIDES}, openings)
        goals = {s:legacy(s, paths[s][-1]) for s in SIDES}
        via = [{s:legacy(s, paths[s][i]) for s in SIDES} for i in range(1, count-1)]
        candidate = plan_cumotion(anchor, self.native, goals=goals, objects=objects, phase=phase, via=via)
        rows = [isaac_row(row) for row in candidate.rows]
        self.phases.append(phase)
        return {s:np.asarray([row[s] for row in rows]) for s in SIDES}


class IsaacTask:
    def __init__(self, folder, source, job_id):
        self.folder = Path(folder)
        self.seq = 0
        self.info = dict(source=source, job_id=job_id, simulation_only=True,
                         hardware_initialized=False, phases=[], commands=0)
        self.stage("initializing")

    def check(self):
        if (self.folder/"cancel").exists():
            raise InterruptedError("Dive simulation cancelled")

    def stage(self, name):
        self.check()
        self.info["stage"] = name
        write_json(self.folder/"progress.json", self.info)

    def setup(self, arms, robot, indices, fingers):
        for side in SIDES:
            meta = arms[side].metadata
            require(meta["backend"] == "t701_sdk_wsl" and meta["hardware_initialized"] is False
                    and meta.get("mesh_validation"), "expected offline SDK with mesh validation")
            names = tuple(robot.dof_names[int(i)] for i in indices[side])
            require(names == tuple(arms[side].names) == OLD_NAMES[side], "wrong arm profile")
            require(tuple(robot.dof_names[int(i)] for i in fingers[side]) ==
                    (f"A_{side[0]}_gripperA", f"A_{side[0]}_gripperB"), "wrong finger order")
        self.info["offline_sdk_verified"] = True
        self.stage("capture")

    def perceive(self, report, optical):
        # The fixed T701 URDF is imported at the Isaac world origin.
        scene = foundation_pose(report, optical, np.eye(4), capture_id=self.info["job_id"],
                                calibration_id="isaac-virtual-d435i")
        require(set(scene["objects"]) == set(TARGETS), "two distinct FP targets required")
        for name, side in TARGETS.items():
            y = scene["objects"][name]["base_from_object"][1][3]
            require(y > 0 if side == "left" else y < 0, "unexpected carton assignment")
        write_json(self.folder/"dive_scene.json", scene)
        self.info["pose_backend"] = report["backend"]
        self.stage("grasp_selection")
        return scene["objects"]

    def plans(self, segments, planner):
        require(tuple(seg.phase for seg in segments) == PHASES, "missing manipulation phase")
        require(tuple(x["phase"] for x in planner.plans) == PHASES and
                all(x["success"] and x["mesh_samples"] > 0 for x in planner.plans),
                "cuMotion mesh preflight incomplete")
        self.info["planner"] = planner.metadata["backend"]
        self.info["native_version"] = planner.metadata["native_version"]
        self.stage("planned")

    def begin(self, phase):
        require(phase == PHASES[len(self.info["phases"])], "wrong phase order")
        self.info["phases"].append(phase)
        self.stage(phase)

    def command(self, row):
        self.check()
        out = validate_command(row, self.seq)
        self.info["commands"] += 1
        return out

    def observe(self, sim_s, q, gaps, velocities, images):
        self.seq += 1
        state = isaac_state(self.seq, q, gaps, velocities)
        packet = dict(sim_s=float(sim_s), phase=self.info["stage"], state=state.wire())
        write_json(self.folder/"feedback.json", packet)
        with (self.folder/"observations.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(packet, allow_nan=False)+"\n")
        # RGB for LV. The depth input to FoundationPose remains metric and uncompressed.
        if self.seq % 3 == 1:
            from PIL import Image
            for name, rgb in images():
                tmp = self.folder/(name+".tmp")
                Image.fromarray(rgb).resize((480, 360)).save(tmp, format="JPEG", quality=82)
                try:
                    os.replace(tmp, self.folder/(name+".color.jpg"))
                except PermissionError:
                    pass

    def lift(self, heights):
        self.info["lift_z_m"] = heights
        self.stage("lift_evaluated")
