"""Integration checks against a real WSL SDK service, explicitly enabled."""
import os
from pathlib import Path
import numpy as np
import pytest

from t701_pick.sdk_client import SDKArmClient
from t701_pick.kinematics import Arm as ReferenceFK
from t701_pick.task import TOOL_DOWN

pytestmark = pytest.mark.skipif(os.environ.get("T701_TEST_SDK") != "1", reason="Set T701_TEST_SDK=1 with the WSL service running")
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("side,prefix", [("left", "l"), ("right", "r")])
def test_sdk_fk_matches_simulation_model_on_both_arms(side, prefix):
    client = SDKArmClient(side=side)
    try:
        reference = ReferenceFK(ROOT / "outputs/assets/T701_sim.urdf", side=prefix)
        for q in np.random.default_rng(9).uniform(client.lower, client.upper, (10, 7)):
            np.testing.assert_allclose(client.fk(q), reference.fk(q), atol=1e-9)
        assert client.metadata["sdk_methods"]["inverse_kinematics"] == "Lib.t701_ht.T701HT.inverse_kinematics"
        assert client.metadata["hardware_initialized"] is False
    finally:
        client.close()


def test_sdk_ik_roundtrip_and_bad_request_recovery():
    client = SDKArmClient()
    try:
        q = client.ik([.30, -.22, .2375], TOOL_DOWN)
        moved = client.ik([.302, -.222, .235], TOOL_DOWN, seed=q)
        pose = client.fk(moved)
        np.testing.assert_allclose(pose[:3, 3], [.302, -.222, .235], atol=.0001)
        np.testing.assert_allclose(pose[:3, :3], TOOL_DOWN, atol=.001)
        with pytest.raises(RuntimeError, match="seven"):
            client.fk([0, 0])
        assert client.request("hello")["backend"] == "t701_sdk_wsl"
    finally:
        client.close()


def test_simulation_does_not_import_the_old_ik_solver():
    source = (ROOT / "scripts/run_isaac.py").read_text(encoding="utf-8")
    assert "from t701_pick.kinematics import" not in source
    assert "arm = SDKArmClient(" in source


def test_left_sdk_ik_tracks_a_small_cartesian_displacement():
    client = SDKArmClient(side="left")
    try:
        q = (client.lower + client.upper) / 2
        start = client.fk(q)
        target = start[:3, 3] + [.001, -.001, .001]
        solution = client.ik(target, start[:3, :3], seed=q)
        actual = client.fk(solution)
        np.testing.assert_allclose(actual[:3, 3], target, atol=.0001)
        np.testing.assert_allclose(actual[:3, :3], start[:3, :3], atol=.001)
    finally:
        client.close()
