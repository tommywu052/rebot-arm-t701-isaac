"""WSL conservative convex-hull clearance for the full URDF, fingers included.

Planning uses sampled full-body configurations. Adjacent connected links are
excluded as in the vendor collision demo; all cross-arm pairs remain active.
"""
from pathlib import Path
import os
import numpy as np
import pinocchio as pin
import coal


class DualCollisionGuard:
    def __init__(self, sdk_root, full_mesh=False):
        self.urdf = Path(sdk_root) / "T701-HT_URDF/urdf/T701-HT-gripper.urdf"
        self.model = pin.buildModelFromUrdf(str(self.urdf))
        self.data = self.model.createData()
        previous = os.getcwd()
        try:
            os.chdir(self.urdf.parent)
            self.geometry = pin.buildGeomFromUrdf(self.model, str(self.urdf), pin.GeometryType.COLLISION,
                                                   package_dirs=[str(self.urdf.parent), str(self.urdf.parent.parent)])
        finally:
            os.chdir(previous)
        self.geometry.addAllCollisionPairs()
        self.shapes = []
        for geometry in self.geometry.geometryObjects:
            mesh = geometry.geometry
            if full_mesh:
                self.shapes.append(mesh)
            else:
                mesh.buildConvexHull(True, "Qt")
                self.shapes.append(mesh.convex)
        self.excluded_pairs = []
        for first_index, second_index in [(int(p.first), int(p.second)) for p in self.geometry.collisionPairs]:
            first, second = (self.geometry.geometryObjects[i] for i in (first_index, second_index))
            a, b = first.parentJoint, second.parentJoint
            structural_wrist = any({first.name, second.name} == {f"{prefix}_joint5_link_0", f"{prefix}_joint7_link_0"}
                                   for prefix in ("l", "r"))
            if a == b or self.model.parents[a] == b or self.model.parents[b] == a or structural_wrist:
                self.excluded_pairs.append([first.name, second.name])
                self.geometry.removeCollisionPair(pin.CollisionPair(first_index, second_index))
        self.geom_data = pin.GeometryData(self.geometry)
        self.indices = {side: [self.model.joints[self.model.getJointId(f"A_{prefix}_joint{i}_link")].idx_q
                              for i in range(1, 8)] for side, prefix in [("left", "l"), ("right", "r")]}
        self.finger_indices = {side: [self.model.joints[self.model.getJointId(f"A_{prefix}_gripper{finger}")].idx_q
                                     for finger in ("A", "B")] for side, prefix in [("left", "l"), ("right", "r")]}

    def configuration(self, state):
        q = np.zeros(self.model.nq)
        for side in ("left", "right"):
            values = np.asarray(state[side], dtype=float)
            if values.shape != (7,) or not np.all(np.isfinite(values)):
                raise ValueError("Collision check requires both seven-joint model states")
            q[self.indices[side]] = values
            gap = float(state.get("openings", {}).get(side, .075))
            if not 0 <= gap <= .10:
                raise ValueError("Finger opening out of model range")
            q[self.finger_indices[side]] = [gap / 2, -gap / 2]
        return q

    def check(self, state, table=None, objects=(), margin=.004):
        q = self.configuration(state)
        pin.updateGeometryPlacements(self.model, self.data, self.geometry, self.geom_data, q)
        request = coal.DistanceRequest()
        pin.updateFramePlacements(self.model, self.data)
        violations, closest = [], None
        inter_arm_min = float("inf")
        def consider(distance, first, second, clearance=margin):
            nonlocal closest
            record = {"distance_m": float(distance), "pair": [first, second]}
            if closest is None or distance < closest["distance_m"]:
                closest = record
            if distance < clearance:
                violations.append(record)
        for pair in self.geometry.collisionPairs:
            a, b = pair.first, pair.second
            first, second = self.geometry.geometryObjects[a], self.geometry.geometryObjects[b]
            result = coal.DistanceResult()
            distance = coal.distance(self.shapes[a], self.geom_data.oMg[a], self.shapes[b], self.geom_data.oMg[b], request, result)
            consider(distance, first.name, second.name)
            if (first.name.startswith("l_") and second.name.startswith("r_")) or (first.name.startswith("r_") and second.name.startswith("l_")):
                inter_arm_min = min(inter_arm_min, float(distance))
        obstacles = []
        if table is not None:
            obstacles.append({"name": "table", **table})
        obstacles.extend(objects)
        object_geometry = []
        for obstacle in obstacles:
            size = np.array(obstacle["size"], dtype=float)
            position = np.array(obstacle["position"], dtype=float)
            if obstacle.get("held_by"):
                prefix = "l" if obstacle["held_by"] == "left" else "r"
                frame = self.data.oMf[self.model.getFrameId(f"{prefix}_joint7_link", pin.BODY)]
                position = frame.translation + frame.rotation @ np.array([.180, 0, 0])
                position += np.array([0, 0, -.008])
            shape = coal.Box(*size)
            transform = coal.Transform3s(np.eye(3), position)
            if obstacle["name"] != "table":
                object_geometry.append((obstacle["name"], shape, transform))
            for index, geometry in enumerate(self.geometry.geometryObjects):
                name = geometry.name
                owner = obstacle.get("allow_gripper")
                prefix = "l_" if owner == "left" else "r_" if owner == "right" else ""
                if prefix and name.startswith(prefix + "gripper"):
                    continue  # Only the assigned fingertips may contact this object.
                result = coal.DistanceResult()
                distance = coal.distance(self.shapes[index], self.geom_data.oMg[index], shape, transform, request, result)
                consider(distance, name, obstacle["name"])
        for index, (name_a, shape_a, transform_a) in enumerate(object_geometry):
            for name_b, shape_b, transform_b in object_geometry[index + 1:]:
                result = coal.DistanceResult()
                consider(coal.distance(shape_a, transform_a, shape_b, transform_b, request, result), name_a, name_b)
        return {"safe": not violations, "closest": closest, "violations": violations[:12],
                "inter_arm_distance_m": inter_arm_min,
                "checked_pairs": len(self.geometry.collisionPairs) + len(obstacles) * len(self.geometry.geometryObjects)}

    def path(self, states, table=None, objects=(), margin=.004):
        closest = None
        inter_arm = float("inf")
        for index, state in enumerate(states):
            result = self.check(state, table=table, objects=objects, margin=margin)
            if closest is None or result["closest"]["distance_m"] < closest["distance_m"]:
                closest = result["closest"]
            inter_arm = min(inter_arm, result["inter_arm_distance_m"])
            if not result["safe"]:
                return {**result, "first_unsafe_sample": index, "samples": index + 1}
        return {"safe": True, "closest": closest, "inter_arm_distance_m": inter_arm,
                "samples": len(states), "violations": []}
