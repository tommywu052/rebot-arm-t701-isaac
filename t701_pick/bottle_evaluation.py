"""Post-run PhysX truth metrics. No imports from the scene or robot controller."""
import numpy as np
from scipy.spatial.transform import Rotation


def evaluate(trace,fixture,basket,measured,*,slot=None):
    times = np.array([r['t_s'] for r in trace])
    p = np.array([r['p'] for r in trace])
    g = np.array([r['gap_m'] for r in trace])
    rot = Rotation.from_quat(np.array([r['wxyz'] for r in trace])[:,[1,2,3,0]]).as_matrix()
    phases = np.array([r['phase'] for r in trace])
    lift = phases=='pick_lift'
    transfer = phases=='sort_transfer'
    lower = phases=='sort_lower'
    last = times>times[-1]-1.
    radius = fixture['diameter_m']/2
    b = np.array(basket[0]['position'])
    floor = b[2]+basket[0]['size'][2]/2
    # An enclosing box over the full bottle including handle gives a conservative XY check.
    inner = np.array([basket[1]['size'][0]-2*basket[3]['size'][0],basket[3]['size'][1]])/2
    half = np.abs(rot[last,:2,:])@np.array([fixture['length_m']/2,radius,radius])
    margin = float(np.min(inner-abs(p[last,:2]-b[:2])-half))
    stand = float(abs(p[last,2]-floor-radius).max())
    drift = float(np.max(np.linalg.norm(p[last]-p[-1],axis=1)))
    spin = float(np.degrees((Rotation.from_matrix(rot[last])*Rotation.from_matrix(rot[-1]).inv()).magnitude().max()))
    dh = p[:,2]-p[0,2]
    lift_height = float(dh[lift].max())
    carried = float(dh[transfer].min())
    at_release = float(np.linalg.norm(p[lower][-1,:2]-b[:2]))
    goal=b[:2] if slot is None else np.array(slot)
    slot_error=float(np.linalg.norm(p[lower][-1,:2]-goal))
    final_xy = float(np.linalg.norm(p[-1,:2]-b[:2]))
    reference = np.array(measured['world_from_extent'])
    yaw_error = np.degrees(np.arccos(np.clip(abs(reference[:3,0]@rot[0,:,0]),0.,1.)))
    criteria = dict(lifted=lift_height>=.060,carried_above_rim=carried>=.070,
                    held_until_bin=slot_error<.030 and float(dh[lower][-1])>.010,
                    open_after_release=float(g[last].min())>.070,
                    inside=margin>0.,supported=stand<.003,stable=drift<.002 and spin<3.)
    return dict(passed=all(criteria.values()),checks=criteria,sim_s=times[-1],lift_mm=lift_height*1000,
                transfer_min_lift_mm=carried*1000,grip_gap_mm=float(np.median(g[transfer]))*1000,
                release_xy_error_mm=at_release*1000,center_xy_error_mm=final_xy*1000,
                slot_xy_error_mm=float(np.linalg.norm(p[-1,:2]-goal)*1000),release_slot_error_mm=slot_error*1000,
                min_wall_clearance_mm=margin*1000,rest_height_error_mm=stand*1000,
                last_second_motion_mm=drift*1000,last_second_rotation_deg=spin,
                initial_axis_error_deg=yaw_error,
                initial_center_error_mm=np.linalg.norm(reference[:3,3]-p[0])*1000,
                diameter_error_mm=abs(measured['diameter_m']-2*radius)*1000,
                final_xyz_m=p[-1].tolist())


def evaluate_oreo(trace,report,basket):
    t=np.array([r['t_s'] for r in trace])
    p=np.array([r['oreo']['p'] for r in trace])
    rot=Rotation.from_quat(np.array([r['oreo']['wxyz'] for r in trace])[:,[1,2,3,0]]).as_matrix()
    phase=np.array([r['phase'] for r in trace])
    at_end=t>t[-1]-1.
    height=p[:,2]-p[0,2]
    base=basket[0]
    half=abs(rot[at_end])@(np.array(report['size_m'])/2)
    inner=np.array([base['size'][0]-2*basket[3]['size'][0],basket[3]['size'][1]])/2
    wall=float((inner-abs(p[at_end,:2]-base['position'][:2])-half[:,:2]).min())
    support=base['position'][2]+base['size'][2]/2
    dz=float(abs(p[at_end,2]-half[:,2]-support).max())
    lift=float(height[phase=='oreo_pick_lift'].max())
    carry=float(height[phase=='oreo_sort_transfer'].min())
    drift=float(np.linalg.norm(p[at_end]-p[-1],axis=1).max())
    target=np.array(report['selected']['target'])[:2,3]
    slot_error=float(np.linalg.norm(p[-1,:2]-target))
    origin=np.array(report['pose'])[:3,3]
    release=float(np.linalg.norm(p[phase=='oreo_sort_lower'][-1,:2]-target))
    gap=float(min(r['gap_m'] for r in trace if r['t_s']>t[-1]-1))
    checks=dict(lifted=lift>.060,carried=carry>.070,in_slot=slot_error<.025,
                inside=wall>0.,supported=dz<.003,stable=drift<.002,released=gap>.070)
    return dict(passed=all(checks.values()),checks=checks,lift_mm=lift*1000,
                transfer_min_lift_mm=carry*1000,min_wall_clearance_mm=wall*1000,
                last_second_motion_mm=drift*1000,rest_height_error_mm=dz*1000,
                initial_center_error_mm=float(np.linalg.norm(origin-p[0])*1000),
                slot_xy_error_mm=slot_error*1000,release_slot_error_mm=release*1000,
                final_xyz_m=p[-1].tolist())
