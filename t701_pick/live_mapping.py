"""Synchronous, versioned WSL CUDA fusion for the T701 simulation.

Head frames are integrated during motion. At park, evict transient geometry
and acquire a new planning snapshot with all three calibrated cameras.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import time

import numpy as np


class Worker:
    def __init__(self, home, executable, script, linux, output):
        self.log = (output / (script.stem + '.log')).open('w')
        self.proc = subprocess.Popen(
            ['wsl', '-d', 'Ubuntu-22.04', '--', 'env', 'GLOG_minloglevel=2',
             'LD_LIBRARY_PATH=/usr/lib/wsl/lib', home + executable, '-u', linux(script), '--stream'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, encoding='utf-8', errors='replace')

    def request(self, **job):
        self.proc.stdin.write(json.dumps(job) + '\n')
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            if line.strip() == 'READY':
                return
            self.log.write(line)
        raise RuntimeError('WSL processing stopped, see ' + str(self.log.name))

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
        self.log.close()


class LiveMapper:
    def __init__(self, output, linux, home, root, k, optical, supports):
        self.root = Path(output) / 'fusion'
        self.root.mkdir()
        self.linux = linux
        self.k, self.optical, self.supports = k, optical, supports
        self.history = []
        self.window_count = 0
        self.geometry = Worker(home, '/.venvs/t701-sdk-py310/bin/python',
                               root/'scripts/export_robot_geometry.py', linux, self.root)
        self.mapper = Worker(home, '/t701-nvblox/.venv/bin/python',
                             root/'scripts/run_nvblox_mapping.py', linux, self.root)

    def update(self, now, name, phase, state, depth, poses, sizes, *, wrists=None,
               payload=None, rgb=None):
        started = time.monotonic()
        mode = 'park' if wrists is not None else 'motion'
        number = len(self.history) + 1
        path = self.root / (f'scan-{number:04d}' if wrists is not None else 'working')
        path.mkdir(exist_ok=True)
        depth = np.ascontiguousarray(depth, dtype=np.float32)
        np.savez(path/'observation.npz', depth_m=depth, K=self.k, world_from_optical=self.optical,
                 **({'rgb':rgb} if rgb is not None else {}))
        if wrists is not None:
            for side, image in wrists.items():
                np.save(path/(side+'_d405_depth_m.npy'), image)
            (path/'known_support_geometry.json').write_text(json.dumps(self.supports))
        robot = path/'robot_geometry.json'
        self.geometry.request(state=state, output=self.linux(robot))
        if payload is not None:
            geom = json.loads(robot.read_text())
            geom['robot_boxes'].append(payload)
            robot.write_text(json.dumps(geom))
        world_to_eye = np.linalg.inv(self.optical)
        boxes = {key:dict(optical_from_object=(world_to_eye @ pose).tolist(),size_m=sizes[key])
                 for key,pose in poses.items()} if wrists is not None else {}
        (path/'poses.json').write_text(json.dumps(dict(objects=boxes)))
        renew = wrists is not None or self.window_count >= 3 or not self.window_count
        self.window_count = 1 if renew else self.window_count+1
        self.mapper.request(folder=self.linux(path), mode=mode, renew=renew)
        report = json.loads((path/'report.json').read_text())
        if report['status'] != 'mapped' or report['mode'] != mode:
            raise RuntimeError('Incomplete nvblox update')
        if wrists is not None and report['unmodeled_surfaces']:
            raise RuntimeError('Unresolved elevated TSDF surfaces. Refusing stale path: '+
                               str(report['unmodeled_surfaces']))
        row = dict(frame=number, time_s=now, object=name, phase=phase, mode=mode,
                   renew=renew,depth_sha256=hashlib.sha256(depth.tobytes()).hexdigest(),
                   esdf_sha256=report['esdf_sha256'], observed=report['observed_voxels'],
                   obstacles=report['mapped_obstacles'], views=report['unique_optical_views'],
                   gpu_pipeline_s=report['integration_and_esdf_s'],
                   wall_s=time.monotonic()-started, archive=path.name if wrists is not None else None)
        self.history.append(row)
        with (self.root/'updates.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        return row, path

    def close(self):
        self.mapper.close()
        self.geometry.close()
