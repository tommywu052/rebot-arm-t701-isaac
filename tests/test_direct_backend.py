import os
import numpy as np
import pytest
from t701_pick.dual_plan import state_of,TABLE,Segment
from t701_pick.sdk_client import SDKArmClient


def ready():
    r=np.array([-.47787269,-1.26479591,.69138553,-1.65971661,-1.32694088,-.27872627,2.97318463])
    return {'left':r*[1,-1,-1,1,-1,-1,1],'right':r}


@pytest.mark.skipif(os.environ.get('T701_TEST_SDK')!='1',reason='Requires SDK mesh service')
def test_original_mesh_checks_reject_table_and_cross_arm_without_ros():
    sdk=SDKArmClient()
    try:
        state=state_of(ready(),dict(left=.075,right=.075))
        assert sdk.request('mesh_collision',states=[state],table=TABLE,objects=[])['safe']
        assert not sdk.request('mesh_collision',states=[state],table={'position':[.3,0,.24],'size':[.4,1,.4]},objects=[])['safe']
        bad=state_of({'left':[.23552438,.19051215,-1.44466068,-1.59977034,-1.02125781,.00711728,2.33989072],
            'right':[-.08543218,.09311285,-1.08318286,.16717700,-.83578663,-.36009215,2.22910075]},dict(left=.075,right=.075))
        assert not sdk.request('mesh_collision',states=[bad],table=None,objects=[])['safe']
    finally:
        sdk.close()


@pytest.mark.skipif(os.environ.get('T701_TEST_SDK')!='1',reason='Requires SDK mesh service')
def test_attached_payload_collision_uses_wrist_pose_and_disappears_on_detach():
    sdk=SDKArmClient(side='left')
    try:
        for delta in (0.,-.2):
            q=ready();q['left']=q['left'].copy();q['left'][6]+=delta
            state=state_of(q,dict(left=.075,right=.075))
            tcp=sdk.fk(q['left'])
            center=tcp[:3,3]+tcp[:3,:3]@np.array([.008,0.,0.])
            blocker={'name':'payload_blocker','position':(center+tcp[:3,:3]@np.array([0.,0.,.021])).tolist(),
                     'size':[.01]*3,'allow_gripper':None}
            payload={'name':'left_cube','position':[-5.,-5.,-5.],'size':[.065]*3,
                     'allow_gripper':'left','held_by':'left'}
            assert sdk.request('mesh_collision',states=[state],table=TABLE,objects=[blocker])['safe']
            attached=sdk.request('mesh_collision',states=[state],table=TABLE,objects=[blocker,payload])
            assert not attached['safe'] and set(attached['pair'])=={'left_cube','payload_blocker'}
            detached={**payload,'held_by':None}
            assert sdk.request('mesh_collision',states=[state],table=TABLE,objects=[blocker,detached])['safe']
    finally:
        sdk.close()


@pytest.mark.skipif(os.environ.get('T701_TEST_DIRECT')!='1',reason='Requires cuMotion Python runtime and SDK service')
def test_direct_native_planning_mesh_rejection_and_attachment_lifecycle(tmp_path):
    from t701_pick.native_loader import load_pinned_cumotion
    load_pinned_cumotion()
    from t701_pick.direct_cumotion import DirectCuMotion
    direct=DirectCuMotion(tmp_path)
    q=ready();paths={s:np.repeat(v[None],2,axis=0) for s,v in q.items()}
    gaps=dict(left=.075,right=.075)
    cubes=[dict(name=s+'_cube',position=[.24,y,.2275],size=[.065]*3,allow_gripper=s,held_by=None)
        for s,y in [('left',.34),('right',-.34)]]
    try:
        result=direct.plan_paths('close',paths,gaps,cubes)
        assert len(result['left'])==2
        segment=Segment('close',1.,result,gaps,dict(left=.027,right=.027),cubes)
        assert len(segment.dense_states())>=25
        held=[{**o,'held_by':o['allow_gripper']} for o in cubes]
        direct.plan_paths('lift',paths,gaps,held)
        direct.plan_paths('release',paths,gaps,cubes)
        assert direct.scene_events[1]['attach']==['left_cube','right_cube']
        assert direct.scene_events[2]['detach']==['left_cube','right_cube']
        moving={s:v.copy() for s,v in paths.items()}
        moving['left'][-1,0]+=.002
        native=direct.plan_paths('native',moving,gaps,[])
        np.testing.assert_allclose(native['left'][-1],moving['left'][-1],atol=1e-7)
        assert direct.plans[-1]['plans'][0]['error_code']==1
        blocked=[dict(name='wall',position=[.24,-.34,.24],size=[.2]*3,allow_gripper=None)]
        with pytest.raises(RuntimeError,match='Triangle-mesh'):
            direct.plan_paths('blocked',moving,gaps,blocked)
        assert not direct.plans[-1]['success']
    finally:
        direct.close()
