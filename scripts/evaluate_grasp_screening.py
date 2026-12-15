"""Recompute T701's inexpensive candidate filters, before IK and collision checks.

This is a recorded-data score ablation, not a YAML trial or a measured grasp rate.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def analyze(folder):
    r=json.loads((folder/'sorting_report.json').read_text())
    observations=np.load(folder/'capture/observation.npz')
    g=json.loads((folder/'graspgenx/grasps.json').read_text())['objects']
    poses=json.loads((folder/'pose/report.json').read_text())['objects']
    counts=Counter()
    rows=[]
    for name in r['execution_order']:
        p=poses[name]
        size=p['size_m']
        pose=observations['world_from_optical']@p['optical_from_object']
        data=g[name]
        scores=np.asarray(data['scores'])
        tags=np.asarray(data['candidate_source'])
        tcp=np.array(data['world_from_tcp'])
        near=tcp[:,2,0]<=-.985
        fits=near&(np.abs(tcp[:,:3,1]@pose[:3,:3])@np.asarray(size)<=min(size[:2])+.002)
        target=pose[:3,3]+[0,0,.012 if max(size)>.06 else .020]
        contact=fits&(np.linalg.norm(target-tcp[:,:3,3],axis=-1)<=.035)
        row=dict(object=name)
        for tag in ['obb','diff']:
            for step,flag in [('all',np.ones_like(near)),('near_vertical',near),('fits_width',fits),('contact',contact)]:
                key=step+'_'+tag
                row[key]=int((flag&(tags==tag)).sum())
                counts[key]+=row[key]
        for weight in [0,.20]:
            order=np.argsort(scores+weight*(tags=='obb'))[::-1]
            ix=next((i for i in order if contact[i]),None)
            tag=str(tags[ix]) if ix is not None else 'none'
            key='first_before_ik_bonus_'+str(weight)
            row[key]=tag
            counts[key+'_'+tag]+=1
        rows.append(row)
    return rows,dict(counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    rows,counts=analyze(args.source)
    with (args.output/'grasp_screening.csv').open('w',newline='',encoding='utf-8-sig') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output/'grasp_screening.json').write_text(json.dumps(dict(source=args.source.name,
        scope='Initial point cloud candidates. Ranking only, before IK and CAD checks. No physical commands.',
        counts=counts,rows=rows),indent=2))
    print(counts)
