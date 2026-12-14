from pathlib import Path
import hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[1]


def main():
    output=ROOT/'outputs/moveit-vs-direct-cumotion-5-601'
    manifest=json.loads((output/'manifest.json').read_text())
    transport=json.loads((output/'direct_transport_proof.json').read_text())
    assert transport['listeners']=={'sdk':True,'moveit_gateway':False,'cumotion_tcp':False}
    assert manifest['started_unix']<transport['unix_time']<manifest['completed_unix']
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in manifest['sha256'].items())
    results={};runtime_checks=0;mesh_samples=0
    for backend in ('moveit','direct'):
        summary=json.loads((output/backend/'summary.json').read_text())
        assert summary['seeds']==manifest['seeds'] and len(summary['trials'])==5
        assert summary['passed']==5
        for i,trial in enumerate(summary['trials'],1):
            folder=output/backend/f'trial-{i:02d}'
            assert trial['status']=='passed' and trial['skill_success']
            assert trial['ik_backend']=='t701_sdk_wsl' and trial['appearance_revision']=='white-lime-black-v6'
            assert trial['obstacles']==summary['sampled_obstacles'][i-1]
            assert all(a['lifted'] and a['placed'] for a in trial['arms'].values())
            assert all(not a['metadata']['hardware_initialized'] for a in trial['sdk'].values())
            assert trial['runtime_min_clearance_m']>=.002
            assert trial['collision_policy']['planning_margin_m']==.004
            events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
            assert not any(e['event']=='collision_stop' for e in events)
            runtime_checks+=trial['runtime_collision_checks']
            key='moveit' if backend=='moveit' else 'direct'
            plans=json.loads((folder/(key+'_plans.json')).read_text())
            assert all(p.get('success',True) for p in plans)
            assert trial[key]['phase_request_wall_time_s']==sum(p['request_wall_time_s'] for p in plans)
            assert trial['cumotion_native']['calls']==trial[key]['successful_plans']
            assert trial['cumotion_native']['successful']==trial['cumotion_native']['calls']
            for phase in plans:
                assert len(phase['path'])>=2
                assert [o for o in phase['objects'] if o.get('kind')=='static_obstacle']==trial['obstacles']
            assert all(p['samples']>=25 for p in trial['preflight'] if p['phase'] in ('close','release'))
            if backend=='direct':
                assert trial['action_status'] is None
                assert trial['planner']['backend']=='cumotion_direct_in_process'
                assert trial['planner']['native_version']=='1.1.0' and not trial['planner']['moveit_used']
                assert trial['planner']['cumotion_transport']=='Python call in Isaac Sim process'
                library=Path(trial['planner']['native_module']).parent
                for file in ('cumotion.dll','_cumotion.cp312-win_amd64.pyd'):
                    reference='outputs/envs/cumotion/Lib/site-packages/cumotion/'+file
                    assert hashlib.sha256((library/file).read_bytes()).hexdigest()==manifest['sha256'][reference]
                attachments=json.loads((folder/'attachments.json').read_text())
                assert next(p for p in attachments if p['phase']=='lift')['attach']==['left_cube','right_cube']
                assert next(p for p in attachments if p['phase']=='retreat')['detach']==['left_cube','right_cube']
                assert all(not set(p['attached'])&set(p['world']) for p in attachments)
                assert trial[key]['mesh_samples']>0
                mesh_samples+=trial[key]['mesh_samples']
            else:
                assert trial['action_status']==4
                assert trial[key]['plugin']=='t701_cumotion_moveit/StandalonePlanner'
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',summary['video'],'-f','null','-'],check=True)
        results[backend]={'successful_pairs':summary['passed'],'total_pairs':summary['total']}
    comparison=json.loads((output/'comparison.json').read_text())
    assert comparison['same_cube_and_obstacle_spawns'] and comparison['full_video_decode']=='passed'
    assert int(comparison['video']['nb_frames'])==3045
    assert len(comparison['matched_successful_seeds'])==5
    result={'status':'passed','outcomes':results,'frozen_sources_unchanged':True,
        'same_native_binary_hashes':True,'original_mesh_and_attachment_validation':True,
        'direct_planning_services_off_witness':transport,
        'independent_sdk_runtime_state_checks':runtime_checks,'direct_full_mesh_samples':mesh_samples,
        'original_and_comparison_video_decode':'passed','all_seeds_retained':True,
        'caveat':'Timing includes differences between MoveIt/FCL and phase-batched Coal validation, not only ROS transport.'}
    (output/'validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
