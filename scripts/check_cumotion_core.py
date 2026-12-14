"""Native standalone smoke, SDK FK parity and GPU obstacle rejection."""
from pathlib import Path
import json
import socket
import sys
import numpy as np
import cumotion as c

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.sdk_client import SDKArmClient
from t701_pick.task import TOOL_DOWN


def rpc(request):
    endpoint = json.loads((ROOT/'outputs/cumotion-service/endpoint.json').read_text())
    with socket.create_connection((endpoint['host'], endpoint['port']), timeout=30) as sock:
        stream = sock.makefile('rwb')
        stream.write((json.dumps(request)+'\n').encode())
        stream.flush()
        result = json.loads(stream.readline())
        if not result['ok']:
            raise RuntimeError(result['error'])
        return result['result']


def main():
    folder = ROOT/'outputs/assets/cumotion'
    model = c.load_robot_from_file(str(folder/'t701_open.xrdf'), str(folder/'t701.urdf'))
    q = []
    for side, y in [('left', .34), ('right', -.34)]:
        client = SDKArmClient(side=side)
        q.extend(client.ik([.24, y, .2375], TOOL_DOWN))
        client.close()
    q = np.asarray(q)
    errors = {}
    for index, side in enumerate(('left', 'right')):
        sdk = SDKArmClient(side=side)
        expected = sdk.fk(q[index*7:index*7+7])
        actual = model.kinematics().pose(q, side+'_tcp')
        error = float(np.max(np.abs(np.asarray(actual.translation)-expected[:3,3])))
        assert error < 1e-8, (side, error)
        assert np.max(np.abs(actual.rotation.matrix()-expected[:3,:3])) < 1e-8
        errors[side] = error
        sdk.close()
    target = np.array(q).copy()
    target[[0,7]] += .002
    table = {'id': 'table', 'position': [.37,0,.075], 'size': [.4,1,.05], 'rotation': np.eye(3).tolist()}
    request = {'op': 'plan', 'id': 'core-check', 'start': q.tolist(), 'target': target.tolist(),
               'attached_payloads': [], 'obstacles': [table]}
    valid = rpc(request)
    assert valid['success'], valid
    np.testing.assert_allclose(valid['path'][-1], target, atol=1e-8)
    request['id'] = 'core-obstacle-rejection'
    request['obstacles'] = [{'id':'blocking_box','position':[0,0,.3],'size':[2,2,2],'rotation':np.eye(3).tolist()}]
    blocked = rpc(request)
    assert not blocked['success'], blocked
    result = {'status': 'passed', 'library': c.__version__, 'sdk_fk_max_error_m': errors,
              'native_gpu_plan': valid['status'], 'blocked_gpu_plan': blocked['status'], 'ros_imported': False}
    (ROOT/'outputs/cumotion-service/core-validation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
