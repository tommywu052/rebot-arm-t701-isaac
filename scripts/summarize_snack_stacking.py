"""Aggregate every physical stacking attempt, including perception/IK failures."""
from pathlib import Path
import csv,json,subprocess
ROOT=Path(__file__).resolve().parents[1];base=ROOT/'outputs/snack-stacking'
rows=[]
for folder in sorted(base.glob('trial-*')):
    path=folder/'stacking_report.json'
    if not path.exists():continue
    r=json.loads(path.read_text());e=r.get('evaluation',{});g=r.get('objects',{}).get(r['top_object'],{}).get('grasp_selection',{})
    def metric(key,multiplier=1.):return e[key]*multiplier if key in e else None
    row={'trial':folder.name,'status':r['status'],'top':r['top_object'],'bottom':r['bottom_object'],
         'xy_error_mm':metric('xy_error_m',1000),'support_gap_mm':metric('support_gap_m',1000),
         'overlap_percent':metric('overlap_fraction',100),'yaw_error_deg':metric('yaw_error_deg'),
         'max_stability_drift_mm':max(e['max_position_drift_m'].values())*1000 if e.get('max_position_drift_m') else None,
         'bottom_shift_mm':metric('bottom_shift_m',1000),'physical_lifted':r.get('physical_lifted',False),
         'native_cumotion_calls':r.get('planning',{}).get('native_calls',0),'runtime_mesh_checks':r.get('runtime_mesh_checks'),
         'grasp_source':g.get('source',''),'grasp_confidence':g.get('confidence',''),'ik_seed_strategy':g.get('ik_seed_strategy',''),
         'failure':r.get('error','').split(': [[')[0],'video':r.get('video',''),'pipeline_source_sha256':r.get('pipeline_source_sha256',{})}
    for stage in ('stereo','pose'):
        report=folder/stage/'report.json'
        if report.exists():row[stage+'_s']=json.loads(report.read_text()).get('elapsed_s')
    rows.append(row)
(base/'validation.json').write_text(json.dumps({'attempts':rows,'completed':sum(r['status'] in ('passed','failed') for r in rows),
                                             'passed':sum(r['status']=='passed' for r in rows)},indent=2,allow_nan=False),encoding='utf-8')
if rows:
    fields=list(dict.fromkeys(k for r in rows for k in r if k!='pipeline_source_sha256'))
    with (base/'validation.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
lines=['# T701 physical snack stacking','', 'Every attempt is retained. Physics evaluation after release; no physical welding or teleporting.','',
       '| Attempt | Top / bottom | Result | XY mm | Overlap % | Gap mm | 3 s drift mm | Failure |',
       '|---|---|---|---:|---:|---:|---:|---|']
for r in rows:
    def fmt(key,digits=3):return f'{r[key]:.{digits}f}' if r[key] is not None else '—'
    lines.append(f"| {r['trial']} | {r['top']} / {r['bottom']} | {r['status']} | {fmt('xy_error_mm')} | {fmt('overlap_percent',2)} | {fmt('support_gap_mm')} | {fmt('max_stability_drift_mm')} | {r['failure']} |")
(base/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps([{k:r[k] for k in ['trial','status','top','bottom','xy_error_mm','overlap_percent','failure']} for r in rows],ensure_ascii=False))
