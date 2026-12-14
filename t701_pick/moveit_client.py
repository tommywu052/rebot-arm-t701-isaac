"""Standard-message ROS gateway transport; no ROS/Python ABI in Windows Isaac."""
import json
import socket
import time
import numpy as np


class MoveItPlanningError(RuntimeError):
    def __init__(self,result):
        super().__init__(result['error'])
        self.result=result


class MoveItClient:
    def __init__(self, port=18702, timeout=120., pipeline='ompl'):
        self.pipeline = pipeline
        self.socket = socket.create_connection(('127.0.0.1', port), timeout=timeout)
        self.stream = self.socket.makefile('rwb')
        self.metadata = self.request('hello')
        if (self.metadata['backend'] != 'moveit2' or not self.metadata['ready']
                or pipeline not in self.metadata['enabled_pipelines']):
            raise RuntimeError('MoveIt OMPL is not ready')
        self.plans = []

    def request(self, op, **fields):
        self.stream.write((json.dumps({'op': op, **fields}, allow_nan=False)+'\n').encode())
        self.stream.flush()
        line = self.stream.readline(16 * 1024 * 1024)
        if not line:
            raise ConnectionError('MoveIt gateway closed the connection')
        result = json.loads(line)
        if not result['ok']:
            raise RuntimeError(result['error'])
        value=result['result']
        if op=='plan' and not value.get('success',True):
            raise MoveItPlanningError(value)
        return value

    def plan_paths(self, phase, paths, openings, objects):
        joined = np.concatenate([paths[s] for s in ('left', 'right')], axis=1)
        began=time.perf_counter()
        try:
            result = self.request('plan', pipeline=self.pipeline, phase=phase, waypoints=joined.tolist(), openings=openings, objects=objects)
        except Exception as error:
            self.plans.append({'phase':phase,'requested_waypoints':joined.tolist(),'openings':openings,
                'objects':objects,'success':False,'error':str(error),'plans':[],
                **getattr(error,'result',{}),
                'request_wall_time_s':time.perf_counter()-began})
            raise
        result['request_wall_time_s']=time.perf_counter()-began
        self.plans.append({'phase': phase, 'requested_waypoints': joined.tolist(),
                           'openings': openings, 'objects': objects, **result})
        if not result.get('success',True):
            raise RuntimeError(result['error'])
        path = np.asarray(result['path'])
        return {'left': path[:, :7], 'right': path[:, 7:]}

    def close(self):
        self.stream.close()
        self.socket.close()
