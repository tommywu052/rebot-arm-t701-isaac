import os
import numpy as np
import pytest
from t701_pick.obstacles import tabletop_obstacles
from t701_pick.dual_plan import placements


def test_twenty_scenes_are_reproducible_and_have_clear_grasp_and_drop_zones():
    scenes=[]
    for seed in range(20261208,20261228):
        boxes=tabletop_obstacles(seed,3)
        assert boxes==tabletop_obstacles(seed,3) and len(boxes)==3
        protected=list(placements(seed).values())+[[.30,.34,0],[.30,-.34,0]]
        for box in boxes:
            p,s=np.array(box['position']),np.array(box['size'])
            assert abs(p[2]-s[2]/2-.10)<1e-12
            assert .17<=p[0]-s[0]/2 and p[0]+s[0]/2<=.57
            assert all(not np.all(np.abs(p[:2]-q[:2])<s[:2]/2+.075) for q in np.array(protected))
        scenes.append(str(boxes))
    assert len(set(scenes))==20


@pytest.mark.skipif(os.environ.get('T701_TEST_MOVEIT')!='1',reason='Requires MoveIt and native GPU')
@pytest.mark.parametrize('pipeline',['ompl','cumotion'])
def test_static_obstacle_blocks_both_planners_and_is_removed_for_the_next_scene(pipeline):
    from t701_pick.moveit_client import MoveItClient
    client=MoveItClient(pipeline=pipeline)
    r=np.array([-.47787269,-1.26479591,.69138553,-1.65971661,-1.32694088,-.27872627,2.97318463])
    start=np.r_[r*[1,-1,-1,1,-1,-1,1],r];target=start.copy();target[[0,7]]+=.002
    req=dict(phase='obstacle_test',waypoints=[start.tolist(),target.tolist()],openings=dict(left=.075,right=.075))
    try:
        blocker=dict(name='test_obstacle',position=[.24,-.34,.24],size=[.2]*3,allow_gripper=None,held_by=None)
        with pytest.raises(RuntimeError,match='failed'):
            client.request('plan',pipeline=pipeline,objects=[blocker],**req)
        result=client.request('plan',pipeline=pipeline,objects=[],**req)
        assert result['success'] and result['plans'][0]['error_code']==1
        cubes=[dict(name=side+'_cube',position=[.24,y,.2375],size=[.065]*3,
                    allow_gripper=side,held_by=side) for side,y in [('left',.34),('right',-.34)]]
        stationary={**req,'waypoints':[start.tolist(),start.tolist()]}
        # Attachment removes world geometry automatically; no duplicate REMOVE.
        assert client.request('plan',pipeline=pipeline,objects=[{**o,'held_by':None} for o in cubes],**stationary)['success']
        assert client.request('plan',pipeline=pipeline,objects=cubes,**stationary)['success']
        assert client.request('plan',pipeline=pipeline,objects=[{**o,'held_by':None} for o in cubes],**stationary)['success']
        assert client.request('plan',pipeline=pipeline,objects=[],**req)['success']
    finally:
        client.close()
