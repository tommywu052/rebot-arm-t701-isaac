"""Offline native-GPU tuning on saved same-seed SDK requests; no robot execution."""
from pathlib import Path
import json
import time
import argparse
import numpy as np
import cumotion as c

ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/'outputs/assets/cumotion'
PREVIOUS=ROOT/'outputs/ompl-cumotion-comparison-601/ompl'
COMMON={'trajopt/pbo/enabled':False,
 'trajopt/lbfgs/cost/cspace_position_limit_penalty/activation_distance':0.,
 'trajopt/lbfgs/cost/self_collision_penalty/activation_distance':.004,
 'trajopt/lbfgs/cost/world_collision_penalty/activation_distance':.004}
PROFILES={
 'previous':{},
 'local_32':{'trajopt/num_seeds':4,'trajopt/num_knots_per_trajectory':32,
             'trajopt/lbfgs/initial_iterations':32,'trajopt/num_retiming_iterations':0,
             'trajopt/initial_timestep_scaling_factor':1.2},
 'local_64':{'trajopt/num_seeds':4,'trajopt/num_knots_per_trajectory':32,
             'trajopt/lbfgs/initial_iterations':64,'trajopt/num_retiming_iterations':0,
             'trajopt/initial_timestep_scaling_factor':1.2},
 'local_16_knots':{'trajopt/num_seeds':4,'trajopt/num_knots_per_trajectory':16,
             'trajopt/lbfgs/initial_iterations':32,'trajopt/num_retiming_iterations':0,
             'trajopt/initial_timestep_scaling_factor':1.2}}


def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--profile',choices=list(PROFILES))
 parser.add_argument('--full',action='store_true')
 args=parser.parse_args()
 c.set_log_level(c.LogLevel.ERROR)
 cases=[]
 for trial in range(1,4):
  phases=json.loads((PREVIOUS/f'trial-{trial:02d}/moveit_plans.json').read_text())
  for phase in phases:
   if phase['phase'] in ('close','release'):continue
   points=phase['requested_waypoints']
   for index in (range(24) if args.full else (0,11,21,23)):
    cases.append({'seed':20261207+trial,'phase':phase['phase'],'interval':index+1,
                  'start':points[index],'target':points[index+1],'objects':phase['objects']})
 results={}
 for name,settings in PROFILES.items():
  if args.profile and name!=args.profile:continue
  models={}
  records=[]
  for mode in ('open','held'):
   robot=c.load_robot_from_file(str(ASSETS/f't701_{mode}.xrdf'),str(ASSETS/'t701.urdf'))
   world=c.create_world();view=world.add_world_view()
   cfg=c.create_default_trajectory_optimizer_config(robot,'left_tcp',view)
   for key,value in {**COMMON,**settings}.items():
    assert cfg.set_param(key,value),(key,value)
   opt=c.create_trajectory_optimizer(cfg)
   models[mode]=(world,view,opt,[])
  for case in cases:
   mode='held' if any(o.get('held_by') for o in case['objects']) else 'open'
   world,view,opt,handles=models[mode]
   for handle in handles:world.remove_obstacle(handle)
   handles.clear()
   obstacles=[{'position':[.37,0,.075],'size':[.4,1.,.05]}]
   obstacles += [dict(position=o['position'],size=[.035]*3) for o in case['objects'] if not o.get('held_by')]
   for obj in obstacles:
    box=c.create_obstacle(c.Obstacle.Type.CUBOID)
    box.set_attribute(c.Obstacle.Attribute.SIDE_LENGTHS,np.array(obj['size'],dtype=float))
    handles.append(world.add_obstacle(box,c.Pose3.from_translation(np.array(obj['position'],dtype=float))))
   view.update()
   start,target=np.asarray(case['start']),np.asarray(case['target'])
   began=time.perf_counter()
   try:
    result=opt.plan_to_cspace_target(start,c.TrajectoryOptimizer.CSpaceTarget(target))
   except RuntimeError as error:
    records.append({'seed':case['seed'],'phase':case['phase'],'interval':case['interval'],
                    'success':False,'seconds':time.perf_counter()-began,'status':str(error)})
    continue
   elapsed=time.perf_counter()-began
   success=result.status()==c.TrajectoryOptimizer.Results.Status.SUCCESS
   record={k:case[k] for k in ('seed','phase','interval')}
   record.update(success=success,seconds=elapsed,status=str(result.status()))
   if success:
    tr=result.trajectory();domain=tr.domain()
    path=np.array([tr.eval(float(t)) for t in np.linspace(domain.lower,domain.upper,65)])
    record['corridor_excess_rad']=float(np.max(np.abs(path-(start+target)/2)-(np.abs(target-start)/2+.02)))
    record['endpoint_error_rad']=float(np.max(np.abs(path[-1]-target)))
   records.append(record)
  results[name]={'settings':{**COMMON,**settings},'cases':len(records),
    'successes':sum(r['success'] for r in records),
    'corridor_failures':sum(r.get('corridor_excess_rad',0)>1e-6 for r in records),
    'max_corridor_excess_rad':max(r.get('corridor_excess_rad',0) for r in records),
    'median_seconds':float(np.median([r['seconds'] for r in records])), 'records':records}
  print(name,{k:v for k,v in results[name].items() if k not in ('settings','records')},flush=True)
  suffix='-'+args.profile if args.profile else ''
  (ROOT/f'outputs/cumotion-tuning{suffix}.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':main()
