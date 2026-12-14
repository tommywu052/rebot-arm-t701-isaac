from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from t701_pick.native_loader import load_pinned_cumotion
load_pinned_cumotion()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
try:
    import cumotion as c
    import numpy as np
    record={'version':c.__version__,'module':c.__file__,'python':sys.version,'numpy':np.__version__}
    from t701_pick.cumotion_core import Planner
    t=time.perf_counter()
    planner=Planner(ROOT/'outputs/direct-probe/native.jsonl')
    record.update(initialization_s=time.perf_counter()-t,metadata=planner.request({'op':'hello'}))
    (ROOT/'outputs/direct-probe/result.json').write_text(json.dumps(record,indent=2))
    print('DIRECT_CUMOTION_PROBE',json.dumps(record),flush=True)
finally:
    app.close()
