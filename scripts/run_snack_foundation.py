"""Run real upstream model inference in its Linux environment, without GT access.

Use separate invocations/environments for stereo and pose (upstream Utils clash).
Masks are explicit binary image inputs, e.g. manually annotated or SAM output.
"""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['stereo', 'pose'])
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, help='FoundationStereo .pth with adjacent cfg.yaml')
    p.add_argument('--depth', type=Path, help='Stereo depth .npy; omit for rendered RGB-D baseline')
    p.add_argument('--mask', type=Path, action='append', default=[], help='Binary masks, Oreo then chips')
    p.add_argument('--instances', type=Path, help='Image-derived instance manifest: name, mask, size_m')
    a = p.parse_args()
    if not a.repo.is_dir():
        p.error('Model repository is missing: ' + str(a.repo))
    if a.mode == 'stereo' and (not a.checkpoint or not a.checkpoint.is_file()):
        p.error('FoundationStereo checkpoint is required')
    if a.mode == 'pose' and not a.instances and (len(a.mask) != 2 or not all(m.is_file() for m in a.mask)):
        p.error('Provide two real segmentation masks: --mask oreo.png --mask chips.png')
    a.output.mkdir(parents=True, exist_ok=True)
    report = a.output / 'report.json'
    report.write_text(json.dumps({'status': 'running', 'mode': a.mode}))
    started = time.monotonic()
    try:
        import numpy as np
        from t701_pick.foundation_vision import stereo_depth, top_grasp
        observation = np.load(a.capture / 'observation.npz', allow_pickle=False)
        rgb, k = observation['rgb'], observation['K']
        sys.path.insert(0, str(a.repo.resolve()))
        if a.mode == 'stereo':
            import torch
            from omegaconf import OmegaConf
            from core.foundation_stereo import FoundationStereo
            from core.utils.utils import InputPadder
            cfg = OmegaConf.load(a.checkpoint.parent / 'cfg.yaml')
            if 'vit_size' not in cfg:
                cfg.vit_size = 'vitl'
            model = FoundationStereo(cfg)
            model.load_state_dict(torch.load(a.checkpoint, map_location='cpu', weights_only=False)['model'])
            model = model.cuda().eval()
            images = [torch.as_tensor(np.ascontiguousarray(image)).cuda().float()[None].permute(0, 3, 1, 2)
                      for image in (rgb, observation['right_rgb'])]
            padder = InputPadder(images[0].shape, divis_by=32, force_square=False)
            left, right = padder.pad(*images)
            with torch.inference_mode(), torch.autocast('cuda'):
                disparity = model.forward(left, right, iters=32, test_mode=True)
            disparity = padder.unpad(disparity.float()).cpu().numpy().reshape(rgb.shape[:2])
            v, u = np.indices(disparity.shape)
            disparity[u - disparity < 0] = np.nan
            depth = stereo_depth(disparity, k[0, 0], float(observation['baseline_m']))
            np.save(a.output / 'disparity.npy', disparity)
            np.save(a.output / 'depth_m.npy', depth)
            result = {'status': 'inferred', 'backend': 'NVlabs/FoundationStereo',
                      'valid_depth_fraction': float(np.mean(depth > 0))}
        else:
            from PIL import Image
            import trimesh
            import nvdiffrast.torch as dr
            from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
            depth = np.load(a.depth, allow_pickle=False) if a.depth else observation['depth_m']
            if depth.shape != rgb.shape[:2]:
                raise ValueError('Depth must be registered to the RGB/left optical frame')
            depth = np.asarray(depth, dtype=np.float32).copy()
            depth[~np.isfinite(depth) | (depth <= 0) | (depth > 3.)] = 0
            scorer, refiner, context = ScorePredictor(), PoseRefinePredictor(), dr.RasterizeCudaContext()
            objects = {}
            instances = json.loads(a.instances.read_text()) if a.instances else [
                {'name': name, 'mask': str(path), 'size_m': [.09,.0374,.032]}
                for name,path in zip(('oreo','chips'),a.mask)]
            for instance in instances:
                name, mask_path = instance['name'], Path(instance['mask'])
                mask = np.asarray(Image.open(mask_path).convert('L')) > 0
                if mask.shape != depth.shape or np.count_nonzero(mask & (depth > 0)) < 25:
                    raise ValueError('Mask must align with left RGB and contain valid depth: ' + str(mask_path))
                # Exact dimensions of the existing Carton collision/solid geometry.
                # Untextured mesh has 180-degree geometric ambiguities; no semantic face claim.
                mesh = trimesh.creation.box(extents=instance['size_m'])
                mesh.export(a.output / (name + '_geometry.obj'))
                estimator = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                                           mesh=mesh, scorer=scorer, refiner=refiner, debug=0,
                                           debug_dir=str(a.output / name), glctx=context)
                pose = estimator.register(K=k, rgb=rgb, depth=depth, ob_mask=mask, iteration=5)
                pose = np.asarray(pose)
                try:
                    diagnostic = top_grasp(observation['world_from_optical'], pose)
                except ValueError as error:
                    diagnostic = {'status': 'top_grasp_rejected', 'reason': str(error)}
                objects[name] = {'optical_from_object': pose.tolist(), 'grasp': diagnostic,
                                 'size_m':instance['size_m'], 'category':instance.get('category',name)}
            result = {'status': 'pose_candidates', 'backend': 'NVlabs/FoundationPose',
                      'depth_source': str(a.depth) if a.depth else 'ideal_sim_rgbd',
                      'objects': objects, 'executed': False,
                      'limitations': ['untextured geometry: semantic face ambiguity',
                                      'requires IK, rotated payload collision checks and physics grasp validation']}
        result['elapsed_s'] = time.monotonic() - started
        report.write_text(json.dumps(result, indent=2))
    except BaseException as error:
        report.write_text(json.dumps({'status': 'failed', 'mode': a.mode, 'error': str(error)}, indent=2))
        raise


if __name__ == '__main__':
    main()
