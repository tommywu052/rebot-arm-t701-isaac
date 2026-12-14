from types import SimpleNamespace
import numpy as np
import pytest
from t701_pick import multi_task_plan as task
from t701_pick.dual_plan import Segment


def fixture_motion():
    pose=np.eye(4);pose[:3,3]=[.3,.2,.12]
    return SimpleNamespace(q={'left':np.zeros(7),'right':np.ones(7)},
        gaps={'left':.075,'right':.075},poses={'box':pose.copy(),'prior':pose.copy()},
        owners={'box':'left','prior':'left'},table={})


@pytest.mark.parametrize('fail',[False,True])
def test_whole_task_staging_restores_observed_scene_even_on_failure(monkeypatch,fail):
    motion=fixture_motion();shared=motion.poses;before={n:p.copy() for n,p in shared.items()}
    def select(candidates,name,m,tray,index):
        m.q['left'][:]=2.;m.poses['prior'][:3,3]=[.1,.4,.12]
        if fail:raise RuntimeError('no complete path')
        target=np.eye(4);target[:3,3]=[.15,.3,.12]
        m.pending_segments=[Segment('park',1.,{s:np.ones((2,7)) for s in m.q},dict(m.gaps),dict(m.gaps),[])]
        return np.eye(4),{'source':'diff'},target
    monkeypatch.setattr(task,'select_for_tray',select)
    if fail:
        with pytest.raises(RuntimeError):task.stage_task(motion,['box'],{'box':{}},{'snack':{}},{'box':'snack'})
    else:
        plans=task.stage_task(motion,['box'],{'box':{}},{'snack':{}},{'box':'snack'})
        assert np.allclose(plans['box']['target'][:3,3],[.15,.3,.12])
    assert motion.poses is shared
    assert all(np.array_equal(motion.poses[n],pose) for n,pose in before.items())
    assert np.array_equal(motion.q['left'],np.zeros(7))
    assert motion.gaps=={'left':.075,'right':.075}


def test_cached_path_uses_fresh_support_pose_and_keeps_unreleased_destination():
    motion=fixture_motion();calls=[]
    def check(op,**fields):calls.append(fields);return {'safe':True}
    motion.arms={'left':SimpleNamespace(request=check)}
    paths={s:np.repeat(q[None],2,axis=0) for s,q in motion.q.items()}
    objects=[{'name':'support_prior','position':[0,0,0],'rotation':np.eye(3).tolist()},
             {'name':'support_box','position':[.15,.3,.12],'rotation':np.eye(3).tolist()}]
    segment=Segment('park',1.,paths,dict(motion.gaps),dict(motion.gaps),objects)
    result,record=task.revalidate_task_object(motion,'box',{'segments':[segment]})
    assert record['cached_native_plan_revalidated']
    assert result[0].objects[0]['position']==motion.poses['prior'][:3,3].tolist()
    assert result[0].objects[1]['position']==[.15,.3,.12]
    assert segment.objects[0]['position']==[0,0,0]
    assert len(calls)==1


def test_rejected_cached_path_replans_the_same_model_grasp(monkeypatch):
    motion=fixture_motion();motion.arms={'left':SimpleNamespace(request=lambda *a,**k:{'safe':False,'pair':['arm','prior']})}
    paths={s:np.repeat(q[None],2,axis=0) for s,q in motion.q.items()}
    segment=Segment('pick_approach',1.,paths,dict(motion.gaps),dict(motion.gaps),[])
    plan={'segments':[segment],'grasp':np.eye(4),'target':np.eye(4),'selection':{'source':'diff'}}
    def replan(m,name,grasp,target,selection):
        assert m is motion and name=='box' and grasp is plan['grasp'] and selection is plan['selection']
        return ['new certified native path']
    monkeypatch.setattr(task,'preflight_pick_place',replan)
    result,record=task.revalidate_task_object(motion,'box',plan)
    assert result==['new certified native path'] and record['replanned']


def test_park_keeps_fingers_fixed_until_the_arm_is_at_goal():
    paths={s:np.array([np.zeros(7),np.full(7,.5)]) for s in ('left','right')}
    segment=Segment('park',5.,paths,{'left':.04,'right':.04},{'left':.075,'right':.075},[],schedule='open_at_goal')
    moving=segment.state(.4);opening=segment.state(.9)
    assert np.allclose(moving['left'],.25) and moving['openings']['left']==.04
    assert np.allclose(opening['left'],.5) and np.isclose(opening['openings']['left'],.0575)
    states=segment.dense_states()
    for first,second in zip(states,states[1:]):
        for side in ('left','right'):
            assert np.max(np.abs(np.array(second[side])-first[side]))<=.003+1e-12
            assert abs(second['openings'][side]-first['openings'][side])<=.002+1e-12
            if second['openings'][side]>.04:assert np.allclose(second[side],paths[side][-1])
