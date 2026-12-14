"""Cross-boundary verification against independent URDF FK and sampled paths."""
from pathlib import Path
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.sdk_client import SDKArmClient
from t701_pick.kinematics import Arm as ReferenceFK
from t701_pick.task import TOOL_DOWN, pick_plan
from t701_pick.randomization import sample_positions


def main():
    report = {"fk_checks": {}, "paths": []}
    for side, prefix in [("left", "l"), ("right", "r")]:
        client = SDKArmClient(side=side)
        reference = ReferenceFK(ROOT / "outputs/assets/T701_sim.urdf", side=prefix)
        rng = np.random.default_rng(9)
        maximum = 0.
        for q in rng.uniform(client.lower, client.upper, size=(25, 7)):
            maximum = max(maximum, float(np.max(np.abs(client.fk(q) - reference.fk(q)))))
        assert maximum < 1e-8, maximum
        # A malformed request must fail without poisoning the next RPC.
        try:
            client.fk([0, 0])
            raise AssertionError("Malformed vector was accepted")
        except RuntimeError:
            pass
        assert client.request("hello")["hardware_initialized"] is False
        report["fk_checks"][side] = {"configurations": 25, "max_transform_error": maximum}
        client.close()

    client = SDKArmClient()
    report["sdk_metadata"] = client.metadata
    for index, point in enumerate(sample_positions(), 1):
        started = time.perf_counter()
        q = client.ik([.3, -.22, .2375], TOOL_DOWN)
        current = client.fk(q)[:3, 3]
        worst_jump, worst_position, worst_rotation = 0., 0., 0.
        for waypoint in pick_plan([*point, .1175], [.3, -.32, .1175], lift_height=.1):
            for alpha in np.linspace(0, 1, 25)[1:]:
                target = (1 - alpha) * current + alpha * waypoint.position
                next_q = client.ik(target, TOOL_DOWN, q)
                worst_jump = max(worst_jump, float(np.max(np.abs(next_q - q))))
                pose = client.fk(next_q)
                worst_position = max(worst_position, float(np.linalg.norm(pose[:3, 3] - target)))
                worst_rotation = max(worst_rotation, float(np.max(np.abs(pose[:3, :3] - TOOL_DOWN))))
                q = next_q
            current = waypoint.position
        assert worst_jump < .2, worst_jump
        assert worst_position < .002, worst_position
        record = {"trial": index, "max_joint_step_rad": worst_jump,
                  "max_position_error_m": worst_position, "max_rotation_matrix_error": worst_rotation,
                  "elapsed_seconds": time.perf_counter() - started}
        report["paths"].append(record)
        print(json.dumps(record), flush=True)
    report["rpc_statistics"] = client.statistics
    report["status"] = "passed"
    client.close()
    destination = ROOT / "outputs/wsl-sdk/verification.json"
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["rpc_statistics"]), flush=True)


if __name__ == "__main__":
    main()
