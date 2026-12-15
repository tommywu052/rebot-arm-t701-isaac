"""Recovery must be driven by fresh camera observations and measured maps."""
from types import SimpleNamespace

import numpy as np
import pytest

from t701_pick import dynamic_sorting as ds
from t701_pick import multi_grasp_selection
from t701_pick.dual_plan import Segment
from t701_pick.sorting_disturbances import evaluate


def pose(x, y):
    p = np.eye(4)
    p[:3, 3] = x, y, .116
    return p


def test_moving_carton_matched_by_class_even_when_reordered():
    poses = dict(first=pose(.15, .30), second=pose(.36, .225), third=pose(.35,.295))
    categories = dict.fromkeys(poses, 'oreo')
    def observation(x, y):
        return dict(category='oreo', center_measured=np.array([x, y, .132]))
    observations = dict(a=observation(.349,.296), b=observation(.314,.173), c=observation(.151,.299))
    result = ds.associate(observations,poses,categories,['second','third'],strict=True)
    assert list(ds.changed_objects(result)) == ['second']
    assert result['second'][0] == pytest.approx(np.hypot(.046,.052))
    del observations['b']
    with pytest.raises(RuntimeError,match='second'):
        ds.associate(observations,poses,categories,['second','third'],strict=True)


def make_motion():
    def item(name,x):
        return dict(name=name,position=[x,-.10,.155],size=[.025,.025,.11],static=True)
    prior=item('nvblox_obstacle_1',.290)
    updated=[item('nvblox_obstacle_1',.269),item('nvblox_obstacle_2',.291)]
    calls=[]
    def check(op,**kw):
        assert op=='mesh_collision'
        calls.append(kw)
        bad=any(o['position'][0]==.269 for o in kw['objects'])
        return dict(safe=not bad,pair=['right_snack','nvblox_obstacle_1'] if bad else [])
    arm=SimpleNamespace(request=check,fk=lambda q:pose(q[0],-.10))
    esdf=SimpleNamespace(metadata={'sha256':'new'})
    motion=SimpleNamespace(owners={'green':'right'},arms={'right':arm},obstacles=updated,
                           planner=SimpleNamespace(core=SimpleNamespace(esdf=esdf)),table={})
    gaps=dict(left=.075,right=.030)
    paths={s:np.zeros((2,7)) for s in gaps}
    paths['right'][1,0]=.021
    segment=Segment('sort_transfer',2.,paths,gaps,gaps,[prior])
    original=dict(segments=[segment],grasp=pose(.32,-.05),target=pose(.21,-.16),selection={})
    return motion,original,calls


def test_cached_collision_triggers_full_replan(monkeypatch):
    motion,plan,calls=make_motion()
    fresh=ds.deepcopy(plan['segments'])
    fresh[0].paths['right'][-1,0]=.033
    monkeypatch.setattr(multi_grasp_selection,'preflight_pick_place',lambda *_:fresh)
    updated,event=ds.recover(motion,'green',plan,False,{},None,0)
    assert event['replanned'] and 'nvblox_obstacle_1' in event['reason']
    assert event['old_sha256']!=event['new_sha256']
    assert event['esdf_sha256']=='new'
    assert len(calls[0]['objects'])==2
    assert updated['segments'] is fresh
    assert plan['segments'][0].objects[0]['position'][0]==.290


def test_changed_pose_never_reuses_old_candidates(monkeypatch):
    motion,plan,calls=make_motion()
    def select(proposals,name,m,tray,slot):
        assert proposals=={'fresh':True} and slot==1
        m.pending_segments=ds.deepcopy(plan['segments'])
        return pose(.29,-.11),{},pose(.17,-.3)
    monkeypatch.setattr(ds,'select_for_tray',select)
    updated,event=ds.recover(motion,'green',plan,True,{'fresh':True},None,1)
    assert event['reason']=='source_pose_changed'
    assert not calls and not np.array_equal(updated['grasp'],plan['grasp'])


def test_active_path_conflict_fails_closed():
    motion,plan,calls=make_motion()
    with pytest.raises(RuntimeError,match='Live obstacle'):
        ds.motion_guard(motion,'green',plan['segments'],plan['segments'][0],motion.obstacles)
    assert len(calls[0]['states'])>=8


def test_post_present_only_after_insertion():
    calls=[]
    def check(op,states,objects):
        calls.append((states,len(objects)))
        return {'safe':True}
    samples=[{'time_s':t,'state':i} for i,t in enumerate((.99,1.,1.01))]
    fixture=SimpleNamespace(events={'post':{'time_s':1.}},post={'name':'new'})
    result=evaluate(samples,[{'name':'old'}],fixture,{},SimpleNamespace(request=check))
    assert calls==[([0],1),([1,2],2)] and result['passed']


def test_obstacle_association_ignores_component_renumbering():
    old=[dict(name='first',position=[.295,-.365,.17]),dict(name='second',position=[.295,.365,.17])]
    fresh=[dict(name='first',position=[.268,-.104,.16]),
           dict(name='second',position=[.292,-.36,.172]),
           dict(name='third',position=[.292,.36,.172])]
    assert ds.unmatched(fresh,old)==[fresh[0]]
    assert not ds.unmatched(old,fresh)


def test_signed_separation_bound_uses_carried_box_orientation():
    from scripts.evaluate_dynamic_sorting import payload_separation
    post=dict(position=[.05,0,0],size=[.02,.02,.1])
    size=[.09,.03,.02]
    payload=dict(position=[0,0,0],quaternion_wxyz=[1,0,0,0])
    assert payload_separation(payload,size,post)==pytest.approx(-5)
    payload['quaternion_wxyz']=[2**-.5,0,0,2**-.5]
    assert payload_separation(payload,size,post)==pytest.approx(25)


def test_recovery_report_chart_uses_arrays():
    from scripts.package_dynamic_review import chart
    body=chart(dict(old_tcp=[[.3,-.05,.23],[.2,-.16,.23]],
                    new_tcp=[[.3,-.05,.23],[.25,-.10,.27],[.2,-.16,.23]]),
               dict(position=[.268,-.104,.16],size=[.018,.018,.12]))
    assert body.count('<polyline ')==4 and 'nan' not in body


def test_sparse_post_cap_requires_independent_vertical_depth():
    from scripts.surface_support import vertical_support
    x,y=np.meshgrid(np.arange(4)*.005,np.arange(4)*.005)
    cap=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.215)))
    face=np.column_stack((np.tile(np.arange(7)*.0025,13),np.zeros(91),
                          np.repeat(.153+np.arange(13)*.005,7)))
    assert vertical_support(cap,face,.005) is not None
    assert vertical_support(cap,np.tile(cap,(12,1)),.005) is None
    assert vertical_support(cap,face+[.10,0,0],.005) is None
    assert vertical_support(cap[:4],face,.005) is None
