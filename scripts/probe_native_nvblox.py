"""Verify that the real nvblox field is loaded by the native cuMotion API."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import cumotion as c
from t701_pick.native_esdf import NativeEsdf
esdf=NativeEsdf(ROOT/'outputs/multi-object-sorting/layout-04/nvblox-dev-04/esdf.npz')
world=c.create_world();view=world.add_world_view();handle=esdf.attach(world);view.update()
inspector=c.create_world_inspector(view)
points=np.array([[.295,.365,.21],[.295,-.365,.21],[.38,.0,.3],[.32,.36,.26]])
rows=[{'position':p.tolist(),'nvblox_esdf_m':float(d),'native_cumotion_sdf_m':float(inspector.distance_to(handle,p))}
      for p,d in zip(points,esdf.distances(points,native_padding=False))]
report={'esdf':esdf.metadata,'queries':rows};print(json.dumps(report,indent=2))
assert rows[0]['native_cumotion_sdf_m']<0 and rows[1]['native_cumotion_sdf_m']<0
assert rows[2]['native_cumotion_sdf_m']>0
(ROOT/'outputs/multi-object-sorting/native_esdf_bridge_validation.json').write_text(json.dumps(report,indent=2))
