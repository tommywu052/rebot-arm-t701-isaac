"""Symmetric sorting bounds and phase-matched simulation metrics."""
from pathlib import Path
import os

import numpy as np
import pytest

from scripts.compare_multi_sorting import common_measurements, path_digest, select_plan, tcp
from t701_pick.kinematics import Arm


def test_executed_path_selection_ignores_unused_planner_candidates():
    q = np.zeros((3, 14))
    q[1, 2] = .16
    q[2, 2] = .1
    other = q.copy()
    other[1, 2] = -.12
    candidates = [{'path': q.tolist()}, {'path': other.tolist()}]
    block = np.column_stack(([12, 13, 14], q))
    sc = dict(phase='pick_approach', schedule='synchronized', seconds=2)
    for digest in (None, path_digest(q)):
        assert select_plan(candidates, block, sc, digest) is candidates[0]
    with pytest.raises(ValueError, match='executed commands'):
        select_plan(candidates, block, sc, path_digest(other))


def test_feedback_uses_same_offsets_only():
    one = dict(times_s=np.arange(11)/10, measured_xyz_mm=np.eye(11, 3, k=-10))
    two = dict(times_s=np.arange(10)/10 + 1e-10, measured_xyz_mm=np.zeros((10, 3)))
    assert common_measurements(one, two) == (10, 0, 0)
    two['times_s'] += .05
    with pytest.raises(ValueError, match='matching timestamps'):
        common_measurements(one, two)


@pytest.mark.parametrize('side', ['l', 'r'])
def test_batched_tcp_matches_urdf(side):
    model = Path(__file__).resolve().parents[1] / 'outputs/assets/T701_sim.urdf'
    if not model.exists():
        pytest.skip('Prepare the T701 model before checking FK')
    arm = Arm(model, side)
    q = np.random.default_rng(8).uniform(arm.lower, arm.upper, (10, 7))
    np.testing.assert_allclose(tcp(arm, q), np.array([arm.fk(x)[:3, 3] for x in q])*1000,
                               atol=1e-8, rtol=0)


@pytest.mark.skipif(os.environ.get('T701_TEST_DIRECT') != '1',
                    reason='Requires cuMotion Python runtime and simulation SDK service')
def test_bounded_first_sorting_on_both_arms(tmp_path, monkeypatch):
    from t701_pick.native_loader import load_pinned_cumotion
    load_pinned_cumotion()
    from t701_pick.direct_cumotion import DirectCuMotion
    from t701_pick.dual_plan import SNACK_TABLE
    from t701_pick.task import TOOL_DOWN
    from t701_pick.sdk_client import SDKArmClient

    monkeypatch.setenv('T701_SDK_PORT', '18712')
    ready = {}
    for side, y in [('left', .34), ('right', -.34)]:
        client = SDKArmClient(side=side)
        try:
            assert client.metadata['hardware_initialized'] is False
            ready[side] = client.ik([.24, y, .2375], TOOL_DOWN)
        finally:
            client.close()
    planner = DirectCuMotion(tmp_path, table=SNACK_TABLE, single_payloads=True, world_grippers=True,
                             world_wrists=True, payload_size=(.09, .05, .035),
                             free_space_phases=('pick_approach', 'sort_transfer', 'sort_retreat', 'park'))
    requests = []
    solve = planner.core.request

    def record(request):
        requests.append(request)
        return solve(request)

    monkeypatch.setattr(planner.core, 'request', record)
    try:
        assert planner.bounded_phases == {'pick_approach', 'sort_transfer'}
        for index, (active, fixed) in enumerate([('left', 'right'), ('right', 'left')]):
            paths = {side: np.stack([q, q.copy()]) for side, q in ready.items()}
            paths[active][-1, :2] += [.01, -.012]
            openings = {active: .05, fixed: .075}
            result = planner.plan_paths('pick_approach', paths, openings, [], fixed_sides=(fixed,))
            request = requests[-1]
            moving = slice(index * 7, index * 7 + 7)
            still = slice((1-index) * 7, (1-index) * 7 + 7)
            lower, upper = np.asarray(request['position_lower']), np.asarray(request['position_upper'])
            np.testing.assert_allclose(lower[moving], np.maximum(paths[active].min(0)-.18, planner.lower[moving]))
            np.testing.assert_allclose(upper[moving], np.minimum(paths[active].max(0)+.18, planner.upper[moving]))
            np.testing.assert_allclose(lower[still], np.maximum(ready[fixed]-.0001, planner.lower[still]))
            np.testing.assert_allclose(upper[still], np.minimum(ready[fixed]+.0001, planner.upper[still]))
            assert np.max(abs(result[fixed] - ready[fixed])) <= .0001001
            np.testing.assert_allclose(result[active][[0, -1]], paths[active], atol=1e-7)
            native = planner.plans[-1]['plans'][0]['native']
            assert native['bounded_first'] and native['native_attempts'] == 1
            assert native['num_seeds'] == 4 and native['initial_iterations'] == 32
    finally:
        planner.close()
