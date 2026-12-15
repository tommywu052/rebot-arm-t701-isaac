"""Mapping and event history for a simulation run. Camera and joint inputs only."""
import json
import shutil

import numpy as np

from t701_pick.dynamic_sorting import (associate, changed_objects, unmatched, motion_guard,
                                       refresh_sources, recover)
from t701_pick.live_mapping import LiveMapper


class Monitor:
    def __init__(self, output, linux, home, root, k, optical, plates, motion, posts,
                 categories, candidates, infer, runtime, report):
        self.mapper=LiveMapper(output,linux,home,root,k,optical,plates)
        self.k,self.optical,self.plates=k,optical,plates
        self.output,self.root,self.runtime=output,root,runtime
        self.categories,self.candidates,self.motion=categories,candidates,motion
        self.infer,self.linux=infer,linux
        self.posts=posts
        self.revisions=set()
        self.pending=[]
        self.suspects=[]
        self.alerts=[]
        self.previous=-1.
        self.events=report['dynamic']=dict(scans=[],moved={},live_observations=[],
            period_s=1.0,window_frames=3,source_shift_threshold_mm=15,
            scope='Head RGB-D motion updates. Three-view maps and source registration at park. Sim time pauses for inference.')
        self.notice=''
        self.until=0.
        self.rejected_path=None
        self.before_position=None
        self.review=None

    def moving_update(self, now, name, segment, state, head):
        if now-self.previous<1.0-1e-5:
            return
        self.previous=now
        motion=self.motion
        side=motion.owners[name]
        tcp=motion.arms[side].fk(state[side])
        # Include a measured-tool-aligned envelope for the gripper and
        # carried object. Never query the simulator for their transforms.
        payload=dict(name='tool_load',center=tcp[:3,3].tolist(),rotation=tcp[:3,:3].tolist(),
                     size=[.14,.14,.15])
        row,path=self.mapper.update(now,name,segment.phase,state,head,{},motion.sizes,payload=payload)
        candidates=unmatched(row['obstacles'],self.posts+self.alerts)
        # Require two consecutive consistent surfaces before amending the
        # running CAD guard. Reject single-frame gripper/occlusion artifacts.
        fresh=[o for o in candidates if not unmatched([o],self.suspects,.012)]
        self.suspects=candidates
        if not fresh:
            return
        for i,obstacle in enumerate(fresh):
            obstacle['name']='live_post_'+str(row['frame'])+'_'+str(i)
        self.alerts.extend(fresh)
        samples=motion_guard(motion,name,motion.pending_segments,segment,fresh)
        event=dict(frame=row['frame'],time_s=now,during=name,phase=segment.phase,
                   new=fresh,remaining_path_samples=samples,active_path_clear=True)
        self.events['live_observations'].append(event)
        archive=self.mapper.root/f"alert-{row['frame']:04d}"
        shutil.copytree(path,archive)
        self.notice='nvblox  |  new geometry confirmed  |  current motion checked'
        self.until=now+4.
        print('T701_LIVE '+json.dumps(event),flush=True)

    def parked(self,now,name,pending,rgb,depth,wrists,state,instances):
        motion=self.motion
        matches=associate(instances,motion.poses,self.categories,pending,strict=True)
        shifts=changed_objects(matches)
        directory=self.output/('refresh-'+name)
        updated=refresh_sources(shifts,directory,rgb,depth,self.k,self.optical,motion.poses,
                    motion.sizes,self.categories,motion.owners,self.candidates,self.infer,
                    self.linux,self.root,self.runtime)
        self.revisions.update(updated)
        for n,data in updated.items():
            data.update(time_s=now,after_release=name)
            self.events['moved'][n]=data
        row,path=self.mapper.update(now,name,'parked_rescan',state,depth,motion.poses,motion.sizes,
                                    wrists=wrists,rgb=rgb)
        obstacles=row['obstacles']
        added=unmatched(obstacles,self.posts)
        # Do not silently drop established geometry on loss of visibility.
        if unmatched(self.posts,obstacles):
            raise RuntimeError('Previously mapped obstacle missing at park')
        self.posts=obstacles
        self.alerts=[]
        self.suspects=[]
        self.previous=now
        motion.planner.core.set_esdf(path/'esdf.npz')
        if row['esdf_sha256']!=motion.planner.core.esdf.metadata['sha256']:
            raise RuntimeError('cuMotion did not load current ESDF')
        motion.obstacles=self.plates+obstacles
        row.update(added=added,shifted=list(updated),remaining=list(pending),
                   mask_delta_mm={n:d*1000 for n,(d,_) in matches.items()})
        self.events['scans'].append(row)
        print('T701_PARK '+json.dumps(dict(frame=row['frame'],posts=len(obstacles),added=added,
                                          shifted=list(updated))),flush=True)
        return updated

    def next_plan(self, name, original, tray, slot):
        motion=self.motion
        plan,check=recover(motion,name,original,name in self.revisions,self.candidates[name],tray,slot)
        self.revisions.discard(name)
        self.before_position=None
        self.rejected_path=None
        self.review=None
        if check['replanned']:
            self.rejected_path=np.asarray(check['old_tcp'])
            if name in self.events['moved']:
                data=self.events['moved'][name]
                self.before_position=np.asarray(data['before'])
                self.review=f"FoundationPose  |  {name} moved {data['measured_shift_mm']:.1f} mm  |  new grasp + new plan"
            else:
                self.review='nvblox  |  old path rejected by CAD  |  cuMotion replanned'
            print('T701_REPLAN '+json.dumps({'object':name,'reason':check['reason'][:320]}),flush=True)
        return plan,check

    def close(self):
        history=self.mapper.history
        self.events.update(updates=len(history),motion_updates=sum(x['mode']=='motion' for x in history))
        self.mapper.close()
