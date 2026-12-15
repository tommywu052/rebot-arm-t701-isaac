"""Evaluate RGB detections after inference against projected simulation cuboids.

Replays use each archived camera frame. Neither scene data nor archived masks
are sent to the vision worker. Placed objects use settled poses as a proxy for
the pose at release. The projected hull ignores occlusion.
"""
from pathlib import Path
import argparse
import csv
import itertools
import json
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.grounded import GroundedCamera


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def replay(trial, out):
    project = subprocess.check_output(['wsl','-d','Ubuntu-22.04','--','wslpath','-u',ROOT.as_posix()],
                                      text=True).strip()
    home = subprocess.check_output(['wsl','-d','Ubuntu-22.04','--','printenv','HOME'],text=True).strip()
    camera = GroundedCamera(out,home,lambda p: project+'/'+p.relative_to(ROOT).as_posix())
    try:
        for folder in [trial/'capture', *sorted((trial/'reobservations').iterdir())]:
            dest = out / folder.name
            dest.mkdir()
            with np.load(folder/'observation.npz') as data:
                instances = camera.observe(dest,data['rgb'],data['depth_m'],data['K'],
                                           data['world_from_optical'])
            print(folder.name, len(instances), flush=True)
    finally:
        camera.close()


def pose(position, quaternion):
    result = np.eye(4)
    result[:3,:3] = Rotation.from_quat(np.roll(quaternion,-1)).as_matrix()
    result[:3,3] = position
    return result


def hull(camera, world, size):
    points = np.array(list(itertools.product([-0.5,0.5],repeat=3))) * size
    image = camera @ world @ np.c_[points,np.ones(8)].T
    uv = (image[:2] / image[2]).T
    return uv[ConvexHull(uv).vertices]


def bounds(points):
    return np.r_[points.min(axis=0), points.max(axis=0)]


def iou(a,b):
    inter = np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    return float(inter/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))


def evaluate(trial, out, predictions=None):
    history = read(trial/'sorting_report.json')
    truth = read(trial/'evaluation_initial_ground_truth.json')
    poses = {name:pose(item['position'],item['quaternion_wxyz']) for name,item in truth.items()}
    shift = history.get('evaluation_only_disturbances',{}).get('shift',{})
    frames, records = [], []
    for name in ['capture', *history.get('completed',[])]:
        folder = trial / ('capture' if name=='capture' else 'reobservations/'+name)
        if shift.get('during') == name:
            poses[shift['name']] = pose(shift['settled_position'],shift['settled_quaternion_wxyz'])
        if name != 'capture':
            poses[name] = np.array(history['objects'][name]['evaluation']['final_pose'])
        base = (predictions/name if predictions else folder)/'grounded'
        report = read(base/'predictions.json')
        det = report['instances']
        with np.load(folder/'observation.npz') as data:
            camera = data['K'] @ np.linalg.inv(data['world_from_optical'])[:3]
            if not np.array_equal(np.asarray(Image.open(base.parent/'grounded_rgb.png')),data['rgb']):
                raise ValueError('RGB source mismatch for '+name)
        shapes = {n:hull(camera,world,np.array([.09,.0374,.032] if n.startswith(('oreo','chips'))
                                                  else [.035]*3)) for n,world in poses.items()}
        overlap = np.array([[iou(bounds(shape),np.array(row['box'])) for row in det]
                            for shape in shapes.values()])
        pairs = dict(zip(*linear_sum_assignment(-overlap)))
        hits = 0
        for i,(key,polygon) in enumerate(shapes.items()):
            j = pairs.get(i)
            row = det[j] if j is not None else {}
            box_iou = float(overlap[i,j]) if j is not None else 0.
            pred = row.get('category','')
            mask_iou = 0.
            if box_iou >= .5:
                reference = Image.new('1',tuple(report['image_size']))
                ImageDraw.Draw(reference).polygon([tuple(xy) for xy in polygon],fill=1)
                ref = np.asarray(reference)
                mask = np.asarray(Image.open(base/row['mask'])) > 0
                mask_iou = float((mask & ref).sum() / (mask | ref).sum())
            matched = pred == key.rsplit('_',1)[0] and box_iou >= .5
            hits += int(matched)
            records.append(dict(frame=name,object=key,predicted=pred,correct=matched,
                                box_iou=box_iou,mask_hull_iou=mask_iou,score=row.get('score'),
                                sam_predicted_iou=row.get('sam_iou'),view=row.get('view')))
        frames.append(dict(frame=name,expected=len(poses),predicted=len(det),matched=hits,
                           false_positive=len(det)-hits,missed=len(poses)-hits,
                           dino_s=report['detection_s'],sam_s=report['segmentation_s']))
    stats = {k:sum(f[k] for f in frames) for k in
             ('expected','predicted','matched','false_positive','missed')}
    stats.update(trial=trial.name,frames=len(frames),
                 mean_mask_hull_iou=float(np.mean([r['mask_hull_iou'] for r in records])),
                 median_inference_s=float(np.median([r['dino_s']+r['sam_s'] for r in frames])),
                 mode='replay' if predictions else 'simulation',
                 scope='Post-hoc comparison with projected nominal 3D hulls, box IoU >= 0.5 and same class. '
                       'Occlusion ignored. Settled poses approximate released poses. Frames share the same scene. '
                       'SAM predicted IoU is a model score. Timings exclude model loading and include mask writes.')
    for file, rows in [('instances.csv',records),('frames.csv',frames)]:
        with (out/file).open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out/'metrics.json').write_text(json.dumps(stats,indent=2), encoding='utf8')
    print(json.dumps(stats,indent=2))
    return stats


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('out',type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--replay',action='store_true',help='Re-run the WSL models on archived head RGB')
    mode.add_argument('--predictions',type=Path,help='Evaluate an existing replay')
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    if args.replay:
        replay(args.trial, args.out)
    evaluate(args.trial,args.out,args.out if args.replay else args.predictions)
