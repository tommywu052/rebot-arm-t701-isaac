"""DLS-only, four-symmetry development survey; read-only actual model inputs."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
log=open(ROOT/'outputs/multi-probe-fast.log','w',buffering=1);sys.stdout=log;sys.stderr=log
script=(ROOT/'scripts/probe_multi_model_grasps.py').read_text()
prefix,loop=script.split('rows=[]',1)
exec(prefix)
variant=(ROOT/'t701_pick/multi_grasp_selection.py').read_text().replace('else [0.,np.pi/2]','else [0.,np.pi/2,np.pi,3*np.pi/2]')
exec(variant)
for arm in arms.values():
    real=arm.ik
    arm.ik=lambda *args,_real=real,**kwargs:_real(*args,**{**kwargs,'qp_iterations':0})
exec('rows=[]'+loop)
