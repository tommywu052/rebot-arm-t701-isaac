import os
import json
from pathlib import Path
import numpy as np
import pytest
from t701_pick.dual_plan import Segment, SIDES


@pytest.mark.parametrize('count', [2, 7, 43])
def test_moveit_variable_length_paths_preserve_dense_joint_and_finger_checks(count):
    path = np.zeros((count, 7))
    path[:, 0] = np.linspace(0, .19, count)
    segment = Segment('close', 1., {s: path.copy() for s in SIDES},
                      dict(left=.075, right=.075), dict(left=.027, right=.027), [])
    states = segment.dense_states()
    assert max(np.max(np.abs(np.asarray(b['left']) - a['left'])) for a, b in zip(states[:-1], states[1:])) <= .003 + 1e-10
    assert max(abs(b['openings']['left'] - a['openings']['left']) for a, b in zip(states[:-1], states[1:])) <= .002 + 1e-10
    np.testing.assert_allclose(states[-1]['left'], path[-1])


@pytest.mark.skipif(os.environ.get('T701_TEST_MOVEIT') != '1', reason='Requires native WSL MoveIt service')
@pytest.mark.parametrize('pipeline', ['ompl', 'cumotion'])
def test_native_plan_and_rejection_of_colliding_target_and_disabled_pipeline(pipeline):
    if pipeline == 'cumotion' and os.environ.get('T701_TEST_CUMOTION') != '1':
        pytest.skip('Requires standalone cuMotion service and native MoveIt adapter')
    from t701_pick.moveit_client import MoveItClient
    client = MoveItClient()
    right = np.array([-.47787269, -1.26479591, .69138553, -1.65971661, -1.32694088, -.27872627, 2.97318463])
    left = right * [1, -1, -1, 1, -1, -1, 1]
    start = np.r_[left, right]
    target = start.copy()
    target[[0, 7]] += .002
    request = dict(phase='integration_test', waypoints=[start.tolist(), target.tolist()],
                   openings=dict(left=.075, right=.075), objects=[])
    try:
        valid = client.request('plan', pipeline=pipeline, **request)
        expected_plugin = {'ompl': 'ompl_interface/OMPLPlanner', 'cumotion': 't701_cumotion_moveit/StandalonePlanner'}[pipeline]
        assert valid['plugin'] == expected_plugin and len(valid['plans']) == 1
        np.testing.assert_allclose(valid['path'][-1], target, atol=1e-5)
        with pytest.raises(RuntimeError, match='not enabled'):
            client.request('plan', pipeline='not_installed', **request)
        bad = [.23552438, .19051215, -1.44466068, -1.59977034, -1.02125781, .00711728, 2.33989072,
               -.08543218, .09311285, -1.08318286, .16717700, -.83578663, -.36009215, 2.22910075]
        request['waypoints'] = [start.tolist(), bad]
        with pytest.raises(RuntimeError, match=pipeline + ' failed'):
            client.request('plan', pipeline=pipeline, **request)
    finally:
        client.close()


@pytest.mark.skipif(os.environ.get('T701_TEST_CUMOTION')!='1',reason='Requires GPU, MoveIt and SDK services')
def test_cumotion_seed_20261210_interval22_regression_preserves_corridor_and_clearance():
    from t701_pick.moveit_client import MoveItClient
    from t701_pick.sdk_client import SDKArmClient
    from t701_pick.dual_plan import state_of, query_clearance
    fixture=json.loads((Path(__file__).parent/'fixtures/cumotion_seed_20261210_interval22.json').read_text())['request']
    objects=[{'name':o['id'],'position':o['position'],'size':[.065]*3,
              'allow_gripper':o['id'].split('_')[0],'held_by':None} for o in fixture['obstacles'] if o['id']!='table']
    client=MoveItClient(pipeline='cumotion')
    sdk=SDKArmClient()
    try:
        response=client.request('plan',pipeline='cumotion',phase='regression_seed20261210_interval22',
            waypoints=[fixture['start'],fixture['target']],openings={'left':.075,'right':.075},objects=objects)
        path=np.array(response['path'])
        start,target=np.array(fixture['start']),np.array(fixture['target'])
        assert np.max(np.abs(path-(start+target)/2)-(np.abs(target-start)/2+.02))<=1e-7
        states=[state_of({'left':q[:7],'right':q[7:]},{'left':.075,'right':.075}) for q in path]
        clearance=query_clearance(sdk,states,objects)
        assert clearance['safe'] and clearance['closest']['distance_m']>=.004
    finally:
        client.close()
        sdk.close()
