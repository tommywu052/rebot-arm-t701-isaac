import numpy as np
from t701_pick.multi_sorting import segment_instances,inside_tray,tray_layout

def test_only_four_requested_categories_have_trays():
    assert set(tray_layout())=={'oreo','chips','yellow','green'}

def test_joint_and_finger_sweeps_preserve_collision_sampling_bounds():
    from t701_pick.dual_plan import Segment
    q=np.zeros((3,7));q[1,0]=.010;q[2,0]=.012
    segment=Segment('close',2.,{'left':q,'right':np.zeros_like(q)},
                    {'left':.075,'right':.075},{'left':.027,'right':.075},[])
    states=segment.dense_states()
    assert np.max(np.abs(np.diff([s['left'] for s in states],axis=0)))<=.003+1e-9
    assert np.max(np.abs(np.diff([s['openings']['left'] for s in states])))<=.002+1e-9

def test_reject_high_score_when_it_cannot_reach_matching_tray():
    from t701_pick.snack_plan import select_grasp
    pose=np.eye(4);pose[:3,3]=[.3,.2,.12]
    tcp=np.eye(4);tcp[:3,:3]=np.array([[0,0,1],[0,1,0],[-1,0,0]])
    tcp[:3,3]=pose[:3,3]+[0,0,.01]
    candidates={'scores':[.95,.80],'candidate_source':['obb','obb'],'world_from_tcp':[tcp.tolist(),tcp.tolist()]}
    _,selection=select_grasp(candidates,pose,placement_validator=lambda grasp,row:(row['candidate_index']==1,'bounded placement IK'))
    assert selection['candidate_index']==1
    assert 'placement constraint rejected' in selection['rejected'][0][1]

def test_cube_pose_axis_symmetries_keep_gripper_approach_vertical():
    from itertools import permutations,product
    from t701_pick.multi_grasp_selection import flat_cube_pose
    for order in permutations(range(3)):
        for signs in product((-1,1),repeat=3):
            rotation=np.eye(3)[:,order]*signs
            if np.linalg.det(rotation)<0:continue
            reference=np.eye(4);reference[:3,:3]=rotation
            target=flat_cube_pose(reference,[.2,.2],.1215,0.)
            delta=target[:3,:3]@rotation.T
            assert np.allclose(delta@[0,0,-1],[0,0,-1])
            assert np.isclose(np.linalg.det(target[:3,:3]),1.)

def test_multiple_same_color_instances_and_other_colors():
    # Orthographic-like calibrated pinhole fixture: optical +Z maps to world -Z.
    h,w=240,320;k=np.array([[600,0,160],[0,600,120],[0,0,1.]])
    optical=np.diag([1.,-1.,-1.,1.]);optical[:3,3]=[.32,0.,1.]
    depth=np.full((h,w),.9);rgb=np.full((h,w,3),80,dtype=np.uint8)
    patches=[(20,30,(235,205,8)),(20,95,(235,205,8)),
             (110,30,(8,210,20)),(110,95,(8,210,20)),
             (200,30,(230,8,8)),(200,95,(8,20,230))]
    for x,y,color in patches:
        rgb[y:y+24,x:x+24]=color;depth[y:y+24,x:x+24]=.865
    instances=segment_instances(rgb,depth,k,optical)
    counts={c:sum(v['category']==c for v in instances.values()) for c in ('yellow','green','red','blue')}
    assert counts=={'yellow':2,'green':2,'red':1,'blue':1}
    assert all(v['size_m']==[.035]*3 for v in instances.values())

def test_full_box_footprint_required_for_matching_tray():
    tray=tray_layout()['yellow'];p=np.eye(4);p[:3,3]=[*tray['center'],.1215]
    assert inside_tray(p,[.035]*3,tray)
    p[0,3]+=tray['size'][0]/2-.003
    assert not inside_tray(p,[.035]*3,tray)

def test_touching_image_silhouettes_remain_two_depth_surfaces():
    k=np.array([[600,0,60],[0,600,50],[0,0,1.]])
    optical=np.diag([1.,-1.,-1.,1.]);optical[:3,3]=[.27,.2,1.]
    rgb=np.full((100,120,3),80,dtype=np.uint8);depth=np.full((100,120),.9)
    rgb[30:54,35:83]=[235,205,8]
    depth[30:54,35:59]=.865;depth[30:54,59:83]=.855
    found=segment_instances(rgb,depth,k,optical)
    assert list(found)==['yellow_01','yellow_02']

def test_carton_slots_fit_and_do_not_overlap():
    from scipy.spatial.transform import Rotation
    tray=tray_layout()['oreo'];size=np.array([.09,.0374,.032])
    poses=[]
    for slot in tray['slots']:
        p=np.eye(4);p[:3,:3]=Rotation.from_euler('z',tray['yaw']).as_matrix();p[:3,3]=[*slot,.12]
        assert inside_tray(p,size,tray);poses.append(p)
    # Separation along the package short axis leaves room for release fingers.
    for first,second in zip(poses,poses[1:]):
        assert abs((second[:3,3]-first[:3,3])@first[:3,1])>.067


def test_other_finger_symmetry_is_checked_when_first_complete_path_fails(monkeypatch):
    from types import SimpleNamespace
    from t701_pick import multi_grasp_selection as selection
    calls=[]
    arm=SimpleNamespace(lower=-np.ones(7),upper=np.ones(7),
        ik=lambda *args,**kwargs:np.zeros(7),request=lambda *args,**kwargs:{'safe':True})
    motion=SimpleNamespace(arms={'left':arm,'right':arm},owners={'oreo_01':'left'},
        poses={'oreo_01':np.eye(4)},sizes={'oreo_01':[.09,.0374,.032]},
        q={'left':np.zeros(7),'right':np.zeros(7)},gaps={'left':.075,'right':.075},
        obstacles=[],table={},stationary_static=True,phase=lambda:None)
    def select(candidates,pose,**kwargs):
        grasp=np.eye(4);metadata={'pregrasp_q':[0.]*7,'projected_width_m':.0374,'candidate_index':0}
        ok,detail=kwargs['placement_validator'](grasp,metadata)
        assert ok
        metadata['placement_validation']=detail
        return grasp,metadata
    def preflight(m,name,grasp,target,metadata):
        calls.append(grasp.copy())
        if grasp[1,1]>0:raise RuntimeError('pick_approach blocked')
        return ['fully checked alternative']
    monkeypatch.setattr(selection,'select_grasp',select)
    monkeypatch.setattr(selection,'preflight_pick_place',preflight)
    grasp,metadata,target=selection.select_for_tray({},'oreo_01',motion,tray_layout()['oreo'],0)
    assert len(calls)==2 and np.allclose(grasp[:3,:3],np.diag([1,-1,-1]))
    assert metadata['finger_symmetry_retried_after_path_validation']
    assert motion.pending_segments==['fully checked alternative']
