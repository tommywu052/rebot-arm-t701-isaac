"""Execute the declared simulation cases once, retaining every result."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--cases', type=Path, default=ROOT/'config/snack_validation_cases.json')
p.add_argument('--isaac-root', type=Path, default=Path('C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64'))
p.add_argument('--resume-completed', action='store_true', help='Reuse matching completed reports; never overwrite or reuse running attempts')
a = p.parse_args()
protocol = json.loads(a.cases.read_text())
root = ROOT/'outputs/snack-sorting'
(root/'validation_protocol.json').write_text(json.dumps(protocol, indent=2))
env = dict(os.environ, PYTHONNOUSERSITE='1')
for case in protocol['cases']:
    out = root/case['trial']
    if out.exists():
        saved = out/'sorting_report.json'
        if a.resume_completed and saved.exists():
            prior = json.loads(saved.read_text())
            if (prior['status'] in ('passed', 'failed', 'aborted') and prior['seed'] == case['seed']
                    and prior.get('yaw_degrees') == case['yaw_degrees']):
                print('Reusing completed '+case['trial']+': '+prior['status'], flush=True)
                continue
        raise FileExistsError('Do not overwrite an earlier attempt: '+str(out))
    with (root/(case['trial']+'.log')).open('w') as log:
        print('Running '+case['trial'], flush=True)
        subprocess.run([str(a.isaac_root/'python.bat'), '-s', str(ROOT/'scripts/run_snack_sorting.py'),
            '--headless', '--seed', str(case['seed']), '--yaw', *map(str,case['yaw_degrees']),
            '--output', str(out)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    report = json.loads((out/'sorting_report.json').read_text())
    print(case['trial']+': '+report['status'], flush=True)
subprocess.run([sys.executable, str(ROOT/'scripts/summarize_snack_sorting.py')], cwd=ROOT, check=True)
