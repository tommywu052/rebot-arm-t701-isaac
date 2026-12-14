"""WSL-only, hardware-free binding to the installed T701 SDK's exact methods.

The vendor class inherits a native motor driver. Instead of constructing it,
bind its original kinematic function objects to a configuration-only context.
No SDK source is copied, changed, or replaced with a fake native module.
"""
from pathlib import Path
from types import MethodType
from contextlib import redirect_stdout
import hashlib
import importlib.metadata
import io
import sys

import numpy as np
from scipy.spatial.transform import Rotation


class SDKOfflineArm:
    def __init__(self, sdk_root: Path, side="right", tcp_offset=(.180, 0, 0)):
        self.sdk_root = Path(sdk_root).resolve()
        sys.path.insert(0, str(self.sdk_root / "scripts"))
        import hightorque_robot
        import pinocchio
        from Lib.t701_ht import T701HT
        from Lib.qp_ik import PinocchioOSQPIK
        self.qp_class = PinocchioOSQPIK
        self.tcp_offset = np.array(tcp_offset, dtype=float)
        self.sdk_methods = {}
        names = ["_init_member_variables", "_load_config_file", "_load_joint_limits", "_load_urdf_model",
                 "forward_kinematics", "get_jacobian", "inverse_kinematics",
                 "_inverse_kinematics_dls_single_impl", "_inverse_kinematics_dls_multi_init_impl"]
        for name in names:
            function = getattr(T701HT, name)
            setattr(self, name, MethodType(function, self))
            self.sdk_methods[name] = f"{function.__module__}.{function.__qualname__}"
        config = self.sdk_root / f"T701-HT_robot_param/T701-HT_{side}.yaml"
        with redirect_stdout(io.StringIO()):
            self._init_member_variables()
            self._load_config_file(str(config))
            self.config_dir = str(config.parent)
            self._load_joint_limits()
            self.motor_count = 7
            self.velocity_limits = np.asarray(self.config["robot"]["velocity_limits"])
            self.acceleration_limits = np.asarray(self.config["robot"]["acceleration_limits"])
            self._load_urdf_model()
        self.lower = np.minimum(self.joint_signs * self.joint_limits["lower"], self.joint_signs * self.joint_limits["upper"])
        self.upper = np.maximum(self.joint_signs * self.joint_limits["lower"], self.joint_signs * self.joint_limits["upper"])
        self.names = self.joint_names
        # Preserve the original simulation's starting posture as an IK seed.
        # This is a stored pose, not a call to the former SciPy IK implementation.
        self.default_seed = np.array([-.90698544, -.81427503, 1.05185460, -1.56199368,
                                      -1.13572056, -.63056772, 3.13892936])
        if side == "left":
            self.default_seed *= np.array([1, -1, -1, 1, -1, -1, 1])
        self.metadata = {
            "backend": "t701_sdk_wsl", "side": side,
            "native_version": importlib.metadata.version("hightorque_robot"),
            "native_module": hightorque_robot.__file__, "pinocchio_version": pinocchio.__version__,
            "sdk_source_sha256": hashlib.sha256((self.sdk_root / "scripts/Lib/t701_ht.py").read_bytes()).hexdigest(),
            "sdk_methods": self.sdk_methods, "hardware_initialized": False,
            "joint_names": self.names, "lower": self.lower.tolist(), "upper": self.upper.tolist(),
            "tcp_offset": self.tcp_offset.tolist(), "wire_coordinates": "urdf_model_radians",
        }
        self.statistics = {"fk": 0, "ik": 0, "dls_solutions": 0, "qp_solutions": 0}

    def vector(self, q, bounded=True):
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError("Expected seven finite model joint angles")
        if bounded and (np.any(q < self.lower - 1e-6) or np.any(q > self.upper + 1e-6)):
            raise ValueError("Model joint angle exceeds SDK limits")
        return np.clip(q, self.lower, self.upper) if bounded else q

    def fk_tcp(self, q):
        q = self.vector(q, bounded=False)
        self.statistics["fk"] += 1
        result = self.forward_kinematics(q * self.joint_signs)
        transform = np.array(result["transform"], copy=True)
        transform[:3, 3] += transform[:3, :3] @ self.tcp_offset
        return transform

    def solve(self, position, rotation, seed=None, *, max_iter=1000, qp_max_iter=1200):
        if not 1 <= max_iter <= 2000 or not 0 <= qp_max_iter <= 2400:
            raise ValueError('Invalid SDK IK iteration budget')
        position, rotation = np.asarray(position, dtype=float), np.asarray(rotation, dtype=float)
        if (position.shape != (3,) or rotation.shape != (3, 3)
                or not np.all(np.isfinite(position)) or not np.all(np.isfinite(rotation))
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1., atol=1e-5)):
            raise ValueError("Invalid TCP target")
        seed = self.vector(self.default_seed if seed is None else seed)
        motor_seed = seed * self.joint_signs
        joint7_position = position - rotation @ self.tcp_offset
        self.statistics["ik"] += 1
        with redirect_stdout(io.StringIO()):
            result = self.inverse_kinematics(joint7_position, rotation, init_q=motor_seed,
                                            multi_init=False, eps=1e-5, max_iter=max_iter)
        algorithm = "SDK DLS"
        if result is None:
            # The SDK's bounded QP IK is also used by its VR controller.
            # Use it if the unconstrained DLS step would leave a joint limit.
            solver = self.qp_class(self, joint_limit_margin=0., joint_limit_slowdown_distance=0.)
            solver.reset(posture_reference=motor_seed)
            target = np.eye(4)
            target[:3, :3], target[:3, 3] = rotation, joint7_position
            q = motor_seed.copy()
            for _ in range(qp_max_iter):
                step = solver.step(q, target, .02)
                q = step.joint_position
                if step.position_error < .0002 and step.rotation_error < .001:
                    result = q
                    break
            algorithm = "SDK QP"
        if result is None:
            raise ValueError("T701 SDK IK did not converge")
        model_q = self.vector(result * self.joint_signs)
        achieved = self.fk_tcp(model_q)
        p_error = float(np.linalg.norm(achieved[:3, 3] - position))
        r_error = float(Rotation.from_matrix(rotation @ achieved[:3, :3].T).magnitude())
        if p_error > .002 or r_error > .035:
            raise ValueError(f"T701 SDK IK residual too large: {p_error} m, {r_error} rad")
        self.statistics["dls_solutions" if algorithm == "SDK DLS" else "qp_solutions"] += 1
        return {"q": model_q.tolist(), "algorithm": algorithm, "position_error_m": p_error,
                "rotation_error_rad": r_error}
