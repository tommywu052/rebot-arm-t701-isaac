"""Mesh-free perception and evaluation tests without Isaac, GPU or vendor SDK."""
import numpy as np
import pytest

from t701_pick.bottle_grasp import basket_geometry,filter_candidates,measure
from t701_pick.bottle_evaluation import evaluate


def cylinder(angle,radius=.027):
    theta,axis=np.meshgrid(np.linspace(-1.25,1.25,60),np.linspace(-.09,.09,70))
    points=np.column_stack([axis.ravel(),radius*np.sin(theta.ravel()),.1+radius*(1+np.cos(theta.ravel()))])
    c,s=np.cos(np.radians(angle)),np.sin(np.radians(angle))
    points[:,:2]=points[:,:2]@[[c,s],[-s,c]]+[.33,-.17]
    return points


@pytest.mark.parametrize('yaw',[-29,0,18,48])
def test_fit_uses_cloud(yaw):
    result=measure(cylinder(yaw),.1)
    assert abs(result['axis_deg']-yaw)<.001
    assert abs(result['diameter_m']-.054)<1e-6
    np.testing.assert_allclose(np.array(result['world_from_extent'])[:3,3],[.33,-.17,.127],atol=1e-6)


def test_refuse_oversize():
    with pytest.raises(ValueError,match='diameter'):
        measure(cylinder(-12,.039),.1)


def test_filter_does_not_use_score_alone():
    m=measure(cylinder(0),.1)
    tcp=np.eye(4)
    tcp[:3,:3]=[[0,0,1],[0,1,0],[-1,0,0]]
    tcp[:3,3]=m['contact']
    bad=tcp.copy()
    bad[0,3]+=.04
    wide=tcp.copy()
    wide[:3,1:3]=tcp[:3,[2,1]]
    wide[:3,2]*=-1
    inp=dict(world_from_tcp=[bad,wide,tcp],scores=[.97,.95,.91],candidate_source=['diff','obb','diff'])
    assert [r['rejected'] for r in filter_candidates(inp,m)]==['recenter','opening',None]


def run_eval(final_y=-.415,lift=.105):
    conf=dict(diameter_m=.054,length_m=.18)
    trace=[]
    for i,(phase,x,y,z) in enumerate([('start',.33,-.17,.127),('pick_lift',.33,-.17,.127+lift),
            ('sort_transfer',.33,-.32,.127+lift),('sort_lower',.33,-.415,.15),
            ('settle',.33,final_y,.135),('settle',.33,final_y,.135)]):
        trace.append(dict(t_s=i*.6,phase=phase,p=[x,y,z],gap_m=.075 if phase=='settle' else .054,
                          wxyz=[1.,0.,0.,0.]))
    return evaluate(trace,conf,basket_geometry(),measure(cylinder(0),.1))


def test_physical_criteria():
    assert run_eval()['passed']
    assert not run_eval(lift=0.)['passed']
    # Centre inside the rim, but part of the bottle is outside.
    assert not run_eval(final_y=-.335)['passed']


@pytest.mark.parametrize('angle',[-90.,-75.,75.,90.])
def test_axis_is_undirected_at_boundary(angle):
    pose=np.array(measure(cylinder(angle),.1)['world_from_extent'])
    direction=[np.cos(np.radians(angle)),np.sin(np.radians(angle)),0]
    assert abs(pose[:3,0]@direction)>1-1e-6


def test_negative_ik_branch():
    from pathlib import Path
    from t701_pick.kinematics import Arm
    from t701_pick.bottle_ik import continuous_seeds,margin
    from t701_pick.task import TOOL_DOWN
    from scipy.spatial.transform import Rotation
    urdf=Path(__file__).resolve().parents[1]/'outputs/assets/T701_sim.urdf'
    if not urdf.exists():
        pytest.skip('Needs prepared T701 URDF')
    arm=Arm(urdf)
    arm.side='right'
    pose=np.eye(4)
    pose[:3,3]=[.32,-.196,.1325]
    pose[:3,:3]=Rotation.from_euler('z',-14,degrees=True).as_matrix()@TOOL_DOWN
    starting=(arm.upper+arm.lower)/2
    with pytest.raises(ValueError,match='elbow'):
        continuous_seeds(arm,pose,.106,False,starting)
    pose[:3,1:3]*=-1
    seeds=continuous_seeds(arm,pose,.106,True,starting)
    assert len(seeds)==25 and margin(arm,seeds).min()>.05
    assert np.max(abs(np.diff(seeds,axis=0)))<.13
    for z,q in zip(np.linspace(0,.106,25),seeds):
        solved=arm.fk(q)
        np.testing.assert_allclose(solved[:3,:3],pose[:3,:3],atol=1e-6)
        assert np.linalg.norm(solved[:3,3]-pose[:3,3]-[0,0,z])<.0008


def test_oreo_plate_requires_a_lift_and_placement():
    from t701_pick.bottle_evaluation import evaluate_oreo
    pose=np.eye(4)
    pose[:3,3]=[.27,-.24,.116]
    target=pose.copy()
    target[:3,3]=[.26,-.459,.128]
    report=dict(pose=pose.tolist(),size_m=[.09,.0374,.032],selected=dict(target=target.tolist()))
    trace=[]
    for i,(phase,p) in enumerate([('start',pose[:3,3]),('oreo_pick_lift',[.27,-.24,.212]),
        ('oreo_sort_transfer',[.26,-.459,.22]),('oreo_sort_lower',target[:3,3]),
        ('settle',[.26,-.459,.124]),('settle',[.26,-.459,.124])]):
        trace.append(dict(phase=phase,t_s=i*.6,gap_m=.075,oreo=dict(p=p,wxyz=[1,0,0,0])))
    assert evaluate_oreo(trace,report,basket_geometry(True))['passed']
    trace[1]['oreo']['p']=pose[:3,3]
    assert not evaluate_oreo(trace,report,basket_geometry(True))['passed']


def test_published_bottle_traces_reproduce_placement_checks():
    """Recompute both subjects' results from the public 15 Hz motion samples."""
    import csv
    import json
    from pathlib import Path
    from t701_pick.bottle_evaluation import evaluate_oreo

    folder = Path(__file__).resolve().parents[1] / 'docs/results/bottle'
    runs = json.loads((folder/'validation.json').read_text(encoding='utf-8'))['trials']
    traces = {}
    with (folder/'timeseries.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            frame = dict(t_s=float(row['t_s']), phase=row['phase'], gap_m=float(row['gap_m']),
                         p=[float(row[f'bottle_{a}_m']) for a in 'xyz'],
                         wxyz=[float(row[f'q{a}']) for a in 'wxyz'])
            if row['oreo_x_m']:
                frame['oreo'] = dict(p=[float(row[f'oreo_{a}_m']) for a in 'xyz'],
                                     wxyz=[float(row[f'oreo_q{a}']) for a in 'wxyz'])
            traces.setdefault(row['trial'], []).append(frame)

    assert set(traces) == {r['folder'] for r in runs if r.get('recorded_frames')}
    for run in runs:
        if run['folder'] not in traces:
            assert run['status'] == 'failed' and not run.get('preflight_passed')
            continue
        trace = traces[run['folder']]
        assert len(trace) == run['recorded_frames']
        slot = np.array(run['selected']['target'])[:2, 3]
        result = evaluate(trace, run['fixture_for_evaluation'], run['basket'], run['measured'],
                          slot=slot if run.get('mixed') else None)
        # Solo runs check release against the basket center but report the planned slot.
        result['slot_xy_error_mm'] = np.linalg.norm(trace[-1]['p'][:2] - slot) * 1000
        subjects = [(result, run['evaluation'])]
        if run.get('mixed'):
            subjects.append((evaluate_oreo(trace, run['oreo'], run['basket']), run['oreo']['evaluation']))
        for actual, reported in subjects:
            assert actual['checks'] == reported['checks']
            for key in ('lift_mm', 'slot_xy_error_mm', 'min_wall_clearance_mm'):
                assert actual[key] == pytest.approx(reported[key])
        assert all(actual['passed'] for actual, _ in subjects) == (run['status'] == 'passed')
