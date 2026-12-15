"""Investigate a failed dynamic simulation with a missed post. Offline only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_dynamic_sorting import read, table, signed_at, payload_separation
from scripts.surface_support import vertical_support


def inspect(folder):
    r=read(folder/'sorting_report.json')
    post=r['evaluation_only_disturbances']['post']
    scan=next(s for s in r['dynamic']['scans'] if s['time_s']>post['time_s'])
    d=folder/'fusion'/scan['archive']
    p=np.load(d/'surface_points.npy')
    center=np.asarray(post['position'])
    local=p[np.all(np.abs(p[:,:2]-center[:2])<.025,axis=1)]
    obs=np.load(d/'observation.npz')
    depth=np.load(d/'head_rgbd_filtered_depth.npy')
    k=obs['K']
    transform=obs['world_from_optical']
    v,u=np.nonzero(depth>0)
    z=depth[v,u]
    xyz=np.column_stack(((u-k[0,2])*z/k[0,0],(v-k[1,2])*z/k[1,1],z))
    pts=xyz@transform[:3,:3].T+transform[:3,3]
    column=vertical_support(local,pts[pts[:,2]>.15],.005)
    field_before=signed_at(folder/'nvblox/esdf.npz',post)
    field_after=signed_at(d/'esdf.npz',post)
    trace=read(folder/'evaluation_actual_trace.json')
    samples=[]
    for s in trace:
        if s['time_s']<post['time_s']:
            continue
        gap=payload_separation(s['object_pose'],r['objects'][s['object']]['size_m'],post)
        samples.append(dict(object=s['object'],sim_s=s['time_s'],gap_bound_mm=gap,
                        inferred_overlap=gap<-.001,right_gripper_mm=s['state']['openings']['right']*1000))
    table(folder/'missed_post_samples.csv',samples)
    info=dict(status=r['status'],failure=r['error'],completed=r.get('completed',[]),
              stage=r['current_stage'],measured_surfaces=len(local),
              cap_height_span_mm=float(np.ptp(local[:,2])*1000),
              depth_column_returns=len(column) if column is not None else 0,
              esdf_before=field_before,esdf_after=field_after,
              admitted_obstacles=len(scan['obstacles']),min_sat_gap_mm=min(s['gap_bound_mm'] for s in samples),
              sampled_overlaps=sum(s['inferred_overlap'] for s in samples),
              last_opening_mm=samples[-1]['right_gripper_mm'],
              note='Recorded execution, post-hoc geometry and depth-column replay. No motor commands. Last valid sample precedes the SDK exception.')
    (folder/'missed_post.json').write_text(json.dumps(info,indent=2))
    return info


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    print(json.dumps(inspect(parser.parse_args().folder),indent=2))
