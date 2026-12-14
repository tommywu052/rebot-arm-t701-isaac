import numpy as np

from t701_pick.early_carry import CarryDeviation


class Reference:
    threshold_deg = 2.6

    def distance_deg(self, joints):
        return float(joints[0])


def observe(monitor, *, error, x=.03, opened=False, lifted=True):
    state = np.zeros(16)
    state[0] = error
    state[14:] = .07 if opened else .035
    cubes = np.array([[x, .34, .19], [x, -.34, .19]])
    goals = np.array([[0, .34, .1175], [0, -.34, .1175]])
    return monitor.observe(state, cubes, goals, lifted)


def test_pose_drift_requires_three_sustained_updates_after_grasp():
    monitor = CarryDeviation(Reference())
    assert observe(monitor, error=4, lifted=False) is None
    assert observe(monitor, error=6, opened=True) is None
    assert observe(monitor, error=2.7) is None
    assert observe(monitor, error=3.0) is None
    event = observe(monitor, error=3.2)
    assert event["pose_drift"] and not event["moving_away"]


def test_approaching_goal_and_single_reversal_do_not_trigger():
    monitor = CarryDeviation(Reference())
    for x in [.05, .025, .04, .027, .031]:
        assert observe(monitor, error=1, x=x) is None
    event = observe(monitor, error=1, x=.042)
    assert event["moving_away"] and not event["pose_drift"]
