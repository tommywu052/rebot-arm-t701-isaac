"""Post-hoc FoundationPose metrics; scene truth never feeds inference/control."""
from pathlib import Path
import argparse,csv,itertools,json
import numpy as np
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args()
objects=json.loads((a.folder/'pose/report.json').read_text())['objects']
truth=json.loads((a.folder/'evaluation_initial_ground_truth.json').read_text())
optical=np.load(a.folder/'capture/observation.npz')['world_from_optical']
assert set(objects)==set(truth),'Object identity/count mismatch in evaluation'
rows=[]
for name,obj in objects.items():
    size=np.asarray(obj['size_m']);cube=np.allclose(size,size[0]);symmetries=[]
    for order in itertools.permutations(range(3)) if cube else [(0,1,2)]:
        for signs in itertools.product((-1,1),repeat=3):
            symmetry=np.eye(3)[:,order]*signs
            if np.linalg.det(symmetry)>0:symmetries.append(symmetry)
    estimate=optical@np.asarray(obj['optical_from_object'])
    q=np.asarray(truth[name]['quaternion_wxyz']);actual=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
    error=min(Rotation.from_matrix(actual.T@estimate[:3,:3]@s).magnitude() for s in symmetries)
    rows.append({'object':name,'category':obj['category'],
        'translation_error_mm':float(np.linalg.norm(estimate[:3,3]-truth[name]['position'])*1000),
        'orientation_error_symmetry_aware_deg':float(np.rad2deg(error)),
        'equivalent_geometry_rotations':len(symmetries)})
result={'scope':'Initial camera capture only; post-hoc ground-truth evaluation, never an inference/control input.',
        'rotation_metric':'Geometric symmetry: 4 cuboid rotations or 24 cube rotations; not printed-face orientation accuracy.',
        'objects':rows,'mean_translation_error_mm':float(np.mean([r['translation_error_mm'] for r in rows])),
        'max_translation_error_mm':max(r['translation_error_mm'] for r in rows),
        'mean_orientation_error_symmetry_aware_deg':float(np.mean([r['orientation_error_symmetry_aware_deg'] for r in rows]))}
(a.folder/'perception_validation.json').write_text(json.dumps(result,indent=2))
with (a.folder/'perception_validation.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print(json.dumps({k:v for k,v in result.items() if k!='objects'}))
