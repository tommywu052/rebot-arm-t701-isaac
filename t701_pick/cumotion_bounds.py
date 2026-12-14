"""Transfer MoveIt joint corridors into native cuMotion model bounds.

No clipping/projection of returned paths: the GPU optimizer sees the bounds,
then the original full-mesh MoveIt and SDK validators still check its result.
"""
import json
import xml.etree.ElementTree as ET
import numpy as np
import cumotion as c


def constrained_optimizer(urdf_text, xrdf_data, parameters, view, start, lower, upper):
    robot = ET.fromstring(urdf_text)
    names = xrdf_data['cspace']['joint_names']
    for i,name in enumerate(names):
        limit = robot.find(f"joint[@name='{name}']/limit")
        lo=max(float(limit.get('lower')),float(lower[i]))
        hi=min(float(limit.get('upper')),float(upper[i]))
        if not lo<=start[i]<=hi or hi<=lo:
            raise ValueError('Invalid native corridor for '+name)
        # Enclose exact bounds in float32 so boundary start/goal states remain
        # representable in the native solver. Returned paths still undergo the
        # exact original double-precision bounds and collision checks.
        limit.set('lower',repr(float(np.nextafter(np.float32(lo),np.float32(-np.inf)))))
        limit.set('upper',repr(float(np.nextafter(np.float32(hi),np.float32(np.inf)))))
    data=dict(xrdf_data)
    data['default_joint_positions']={**xrdf_data['default_joint_positions'],
                                     **dict(zip(names,np.asarray(start).tolist()))}
    description=c.load_robot_from_memory(json.dumps(data),ET.tostring(robot,encoding='unicode'))
    config=c.create_default_trajectory_optimizer_config(description,'left_tcp',view)
    for key,value in parameters.items():
        if not config.set_param(key,value):
            raise ValueError('Unsupported cuMotion parameter: '+key)
    return description,c.create_trajectory_optimizer(config)
