"""Real GraspGen-X inference conditioned on the T701 parallel gripper."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('--capture', type=Path, required=True)
p.add_argument('--poses', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--checkpoint-root', type=Path, required=True)
p.add_argument('--gripper', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
os.environ['GRASPGENX_CHECKPOINT_DIR'] = str(a.checkpoint_root)
# The raw sweep-volume API needs no other robot's assets.
os.environ['GRASPGENX_GRIPPER_CFG_DIR'] = str(a.gripper.parent)
import numpy as np
import torch
from graspgenx.grasp_server import GraspGenXSampler
from graspgenx.samplers import run_planner_on_object
from graspgenx.utils.checkpoint_io import load_model_cfg

started = time.monotonic()
torch.manual_seed(701)
cfg = load_model_cfg(a.checkpoint_root/'release/gen', a.checkpoint_root/'release/dis')
gripper = json.loads(a.gripper.read_text())
sampler = GraspGenXSampler.from_sweep_volume(cfg, gripper['sweep_volume'])
observation = np.load(a.capture/'observation.npz')
depth = np.load(a.capture/'selected_depth.npy')
poses = json.loads(a.poses.read_text())
result = {'backend': 'NVlabs/GraspGenX', 'gripper': gripper, 'objects': {}}
for name, data in poses['objects'].items():
    # The official GraspMoE API expects a world cloud with world Z up.
    # FoundationPose may choose a 180-degree symmetric object frame; using that
    # as the scene frame would invert the OBB approach direction.
    from PIL import Image
    mask = np.asarray(Image.open(a.capture/(name+'_mask.png'))) > 0
    v, u = np.nonzero(mask & np.isfinite(depth) & (depth > .05))
    z = depth[v, u]
    k = observation['K']
    points = np.column_stack(((u-k[0, 2])*z/k[0, 0], (v-k[1, 2])*z/k[1, 1], z))
    camera_object = np.asarray(data['optical_from_object'])
    world_optical = observation['world_from_optical']
    points = points @ world_optical[:3, :3].T + world_optical[:3, 3]
    grasps, scores, tags, _ = run_planner_on_object(points.astype(np.float32), sampler,
        planner='graspmoe', num_grasps=100, topk_num_grasps=100,
        moe_num_yaws=20, moe_z_offsets_cm=(-2, -1, 0))
    world_object = observation['world_from_optical'] @ camera_object
    # G canonical axes: X closing, Z approach. TCP axes: X approach, Y closing.
    # Canonical base -> vendor TCP conversion is derived from URDF in gripper file.
    base_tcp = np.asarray(gripper['canonical_from_tcp'])
    tcp_poses = grasps @ base_tcp
    result['objects'][name] = {'world_from_tcp': tcp_poses.tolist(), 'scores': scores.tolist(),
                                'candidate_source': tags}
result['elapsed_s'] = time.monotonic()-started
(a.output/'grasps.json').write_text(json.dumps(result, indent=2))
