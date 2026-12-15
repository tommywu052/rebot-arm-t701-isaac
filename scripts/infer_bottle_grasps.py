"""World-frame points in metres -> raw GraspMoE candidates. No object model or pose."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument('--cloud',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--gripper',type=Path,required=True)
p.add_argument('--checkpoint-root',type=Path,required=True)
a = p.parse_args()
os.environ['GRASPGENX_CHECKPOINT_DIR'] = str(a.checkpoint_root)
os.environ['GRASPGENX_GRIPPER_CFG_DIR'] = str(a.gripper.parent)
from graspgenx.grasp_server import GraspGenXSampler
from graspgenx.samplers import run_planner_on_object
from graspgenx.utils.checkpoint_io import load_model_cfg

t = time.perf_counter()
torch.manual_seed(701)
np.random.seed(701)
cfg = load_model_cfg(a.checkpoint_root/'release/gen',a.checkpoint_root/'release/dis')
gripper = json.loads(a.gripper.read_text())
sampler = GraspGenXSampler.from_sweep_volume(cfg,gripper['sweep_volume'])
points = np.load(a.cloud).astype('f4')
began = time.perf_counter()
poses,scores,tags,_ = run_planner_on_object(points,sampler,planner='graspmoe',
    num_grasps=160,topk_num_grasps=-1,moe_num_yaws=180,moe_z_offsets_cm=(-3,-2,-1))
torch.cuda.synchronize()
tcp = poses@np.asarray(gripper['canonical_from_tcp'])
result = dict(backend='NVlabs/GraspGenX',gripper=gripper,world_from_tcp=tcp.tolist(),
              scores=scores.tolist(),candidate_source=tags,inference_s=time.perf_counter()-began,
              elapsed_s=time.perf_counter()-t)
a.output.write_text(json.dumps(result,indent=2))
