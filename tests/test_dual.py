import os
import numpy as np
import pytest
from t701_pick.perception import detect_color_cube
from t701_pick.dual_plan import Segment, SIDES, placements, state_of, query_clearance
from t701_pick.sdk_client import SDKArmClient


def test_two_colors_are_located_from_the_same_rgbd_frame():
    rgb = np.zeros((80, 100, 3), dtype=np.uint8)
    rgb[30:51, 20:41] = [10, 10, 220]
    rgb[30:51, 60:81] = [220, 10, 10]
    depth = np.full((80, 100), .665)
    k = np.array([[400., 0, 50], [0, 400., 40], [0, 0, 1.]])
    transform = np.diag([1., -1., -1., 1.])
    transform[:3, 3] = [.3, 0, .8]
    blue = detect_color_cube(rgb, depth, k, transform, .1, .035, "blue")
    red = detect_color_cube(rgb, depth, k, transform, .1, .035, "red")
    assert blue.position[0] < .3 < red.position[0]
    assert blue.pixels == red.pixels == 441
    np.testing.assert_allclose(blue.position[2], .1175)


def test_dual_placement_seed_is_reproducible_and_assigns_each_side():
    assert placements(12) == placements(12)
    assert placements(12) != placements(13)
    for seed in range(30):
        sample = placements(seed)
        assert sample["left"][1] > .2 and sample["right"][1] < -.2


def test_dense_path_checks_bound_actual_joint_interpolation_steps():
    path = np.zeros((25, 7))
    path[12:, 0] = np.linspace(0, .2, 13)
    segment = Segment("test", 2., {s: path for s in SIDES},
                      {s: .075 for s in SIDES}, {s: .027 for s in SIDES}, [])
    states = segment.dense_states()
    q = np.array([s["left"] for s in states])
    assert np.max(np.abs(np.diff(q, axis=0))) <= .003 + 1e-12
    np.testing.assert_allclose(q[-1], path[-1])


@pytest.mark.skipif(os.environ.get("T701_TEST_SDK") != "1", reason="Requires WSL collision service")
def test_collision_service_accepts_ready_and_rejects_cross_arm_and_table():
    client = SDKArmClient(timeout=180.)
    try:
        right = np.array([-.47787269, -1.26479591, .69138553, -1.65971661, -1.32694088, -.27872627, 2.97318463])
        left = right * [1, -1, -1, 1, -1, -1, 1]
        state = state_of({"left": left, "right": right}, dict(left=.075, right=.075))
        safe = query_clearance(client, [state])
        assert safe["safe"] and safe["inter_arm_distance_m"] > .20
        # Fixed full-model state with cross-arm penetration, not merely an IK error.
        bad = state_of({
            "left": [.23552438, .19051215, -1.44466068, -1.59977034, -1.02125781, .00711728, 2.33989072],
            "right": [-.08543218, .09311285, -1.08318286, .16717700, -.83578663, -.36009215, 2.22910075]}, dict(left=.075, right=.075))
        blocked = client.request("collision", states=[bad], margin=.004)
        assert not blocked["safe"] and blocked["inter_arm_distance_m"] < 0
        table = client.request("collision", states=[state], table={"position": [.3, 0, .24], "size": [.4, 1, .4]}, margin=.004)
        assert not table["safe"] and any("table" in violation["pair"] for violation in table["violations"])
        exclusions = client.metadata["collision"]["excluded_pairs"]
        assert not any(a.startswith("l_") and b.startswith("r_") or a.startswith("r_") and b.startswith("l_") for a, b in exclusions)
    finally:
        client.close()
