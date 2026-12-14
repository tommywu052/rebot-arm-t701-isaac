"""Independent URDF FK reference for tests; simulation uses the WSL SDK service.

The former SciPy IK implementation has been removed.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from t701_pick.geometry import optical_pose


class Arm:
    def __init__(self, urdf: Path, side="r", tcp_offset=(0.180, 0, 0)):
        root = ET.parse(urdf).getroot()
        self.names = [f"A_{side}_joint{i}_link" for i in range(1, 8)]
        joints = {j.attrib["name"]: j for j in root.findall("joint")}
        self.origins, self.axes, limits = [], [], []
        for name in self.names:
            joint = joints[name]
            origin = joint.find("origin")
            transform = np.eye(4)
            transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            self.origins.append(transform)
            self.axes.append(np.fromstring(joint.find("axis").get("xyz"), sep=" "))
            limit = joint.find("limit")
            limits.append([float(limit.get("lower")), float(limit.get("upper"))])
        self.lower, self.upper = np.array(limits).T
        self.tcp_offset = np.asarray(tcp_offset, dtype=float)

    def fk(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError("Expected seven finite model joint angles")
        transform = np.eye(4)
        for angle, origin, axis in zip(q, self.origins, self.axes):
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(angle * axis).as_matrix()
            transform = transform @ origin @ rotation
        transform[:3, 3] += transform[:3, :3] @ self.tcp_offset
        return transform


