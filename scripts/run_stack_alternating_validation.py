"""Run the two declared random layouts and preserve every attempt."""
from pathlib import Path
import argparse,json,os,subprocess,sys,hashlib,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from t701_pick.stack_randomization import sample_stack_layout
p=argparse.ArgumentParser();p.add_argument('--cases',type=Path,default=ROOT/'config/snack_stack_alternating_random_cases.json')
p.add_argument('--retry-case');p.add_argument('--retry-trial')
a=p.parse_args();protocol=json.loads(a.cases.read_text());base=ROOT/'outputs/snack-stacking'
protocol['sampled_layouts']={c['case_id']:sample_stack_layout(c['seed'],c['top']) for c in protocol['cases']}
manifest=base/'alternating_random_protocol.json'
if bool(a.retry_case)!=bool(a.retry_trial):p.error('Use --retry-case and --retry-trial together')
if a.retry_case:
    frozen=json.loads(manifest.read_text())
    case=next(c for c in frozen['cases'] if c['case_id']==a.retry_case)
    assert sample_stack_layout(case['seed'],case['top'])==frozen['sampled_layouts'][a.retry_case]
    scheduled=[{**case,'trial':a.retry_trial}]
else:
    if manifest.exists():raise FileExistsError('Keep the earlier protocol; choose a separate batch')
    scheduled=protocol['cases']
for c in scheduled:
    if (base/c['trial']).exists():raise FileExistsError('Do not overwrite '+c['trial'])
if not a.retry_case:manifest.write_text(json.dumps(protocol,indent=2))
env=dict(os.environ,PYTHONNOUSERSITE='1')
for c in scheduled:
    out=base/c['trial'];print('RUN '+json.dumps(c),flush=True)
    with (base/(c['trial']+'.log')).open('w',encoding='utf8') as log:
        result=subprocess.run(['C:/Nvidia/isaac-sim-standalone-6.0.1-windows-x86_64/python.bat','-s',str(ROOT/'scripts/run_snack_stacking.py'),
                               '--headless','--random-layout','--seed',str(c['seed']),'--top',c['top'],'--output',str(out)],
                              cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    path=out/'stacking_report.json'
    if not path.exists():raise RuntimeError('Missing report after '+c['trial']+'; inspect its log')
    r=json.loads(path.read_text());r['validation_case_id']=c['case_id'];r['process_exit_code']=result.returncode
    for name,expected in r['pipeline_source_sha256'].items():
        source=ROOT/name
        if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:raise RuntimeError('Source changed during '+c['trial']+': '+name)
        target=out/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    (out/'source_snapshot/manifest.json').write_text(json.dumps(r['pipeline_source_sha256'],indent=2))
    path.write_text(json.dumps(r,indent=2))
    print('RESULT '+json.dumps({'trial':c['trial'],'status':r['status'],'evaluation':r.get('evaluation'),'error':r.get('error','')[:400]}),flush=True)
subprocess.run([sys.executable,str(ROOT/'scripts/summarize_snack_stacking.py')],cwd=ROOT,check=True)
