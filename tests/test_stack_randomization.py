import numpy as np
import pytest
from t701_pick.stack_randomization import sample_stack_layout,separated,BOUNDS

def test_reproducible_rounds_use_different_layouts_and_opposite_orders():
    a=sample_stack_layout(2026121401,'oreo');b=sample_stack_layout(2026121402,'chips')
    assert a==sample_stack_layout(2026121401,'oreo')
    assert a['top_object']==b['bottom_object'] and a['bottom_object']==b['top_object']
    assert a['top_xy']!=b['top_xy'] and a['bottom_xy']!=b['bottom_xy']
    assert a['yaw_degrees']!=b['yaw_degrees']

def test_declared_random_workspace_has_no_initial_interpenetration():
    for seed in range(40):
        for top in ('oreo','chips'):
            r=sample_stack_layout(seed,top);ti=0 if top=='oreo' else 1
            assert separated(r['top_xy'],r['yaw_degrees'][ti],r['bottom_xy'],r['yaw_degrees'][1-ti],BOUNDS['separation_m'])
            assert all(BOUNDS[k][0]<=v<=BOUNDS[k][1] for k,v in zip(('top_x','top_y','bottom_x','bottom_y'),r['top_xy']+r['bottom_xy']))

def test_rotated_overlap_is_rejected():
    assert not separated([.3,.3],20,[.31,.31],-20)
    assert separated([.3,.18],20,[.3,.33],15)
