"""Replay saved SDK waypoint requests through the actual MoveIt/GPU services."""
from pathlib import Path
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.moveit_client import MoveItClient

client = MoveItClient(pipeline='cumotion')
records = []
try:
    for trial in range(1, 4):
        phases = json.loads((ROOT / f'outputs/ompl-cumotion-optimized-601/ompl/trial-{trial:02d}/moveit_plans.json').read_text())
        for phase in phases:
            began = time.perf_counter()
            result = client.request('plan', pipeline='cumotion', phase=phase['phase'],
                waypoints=phase['requested_waypoints'], openings=phase['openings'], objects=phase['objects'])
            records.append({'trial':trial, 'phase':phase['phase'], 'elapsed_s':time.perf_counter()-began, **result})
            (ROOT/'outputs/cumotion-corridor-replay.json').write_text(json.dumps(records, indent=2))
            print(trial, phase['phase'], 'passed', records[-1]['elapsed_s'], flush=True)
finally:
    client.close()
