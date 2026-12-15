"""Ground RGB prompts with Grounding DINO, then prompt SAM 2.1 with the retained boxes.

The WSL worker accepts an RGB file only. It cannot use a simulator pose, depth,
the expected instance counts, a target location, or an old segmentation mask.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torchvision.ops import box_convert, clip_boxes_to_image, nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'config/grounded_sam2.json'
WEIGHTS = Path.home() / 't701-grounded'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class GroundedSAM:
    def __init__(self, config=DEFAULT_CONFIG, weights=WEIGHTS):
        self.cfg = json.loads(config.read_text(encoding='utf8'))
        self.models = {'grounding_dino': 'IDEA-Research/grounding-dino-base',
                       'sam2': 'facebook/sam2.1-hiera-large',
                       'weights_sha256': {k: digest(weights / k / 'model.safetensors')
                                          for k in ('dino', 'sam2')},
                       'config_sha256': digest(config)}
        self.processor = AutoProcessor.from_pretrained(weights / 'dino', local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            weights / 'dino', local_files_only=True).cuda().eval()
        self.sam_processor = Sam2Processor.from_pretrained(weights / 'sam2', local_files_only=True)
        # The 2.1 checkpoint also contains a video memory bank. Use its image model.
        sam, info = Sam2Model.from_pretrained(weights / 'sam2', local_files_only=True,
                                              output_loading_info=True)
        if info['missing_keys'] or info['mismatched_keys']:
            raise RuntimeError(f"Incomplete SAM2 image checkpoint: {info['missing_keys']}")
        self.sam = sam.cuda().eval()

    def boxes(self, image, prompts, threshold, origin=None):
        # Each phrase is an independent token span. A second "cube" token must
        # never decide a different category via a decoded substring match.
        phrases = list(prompts.values())
        if not phrases or any(not p.strip() or '.' in p for p in phrases):
            raise ValueError('Use nonempty phrases without embedded periods')
        inputs = self.processor(images=image, text='. '.join(phrases)+'.',
                                return_tensors='pt').to('cuda')
        end = self.processor.tokenizer.convert_tokens_to_ids('.')
        bounds = [0] + [i for i, token in enumerate(inputs.input_ids[0].tolist()) if token == end]
        outputs = self.detector(**inputs)
        logits = outputs.logits[0].sigmoid().cpu()
        if len(bounds) != len(phrases)+1 or bounds[-1] >= logits.shape[1]:
            raise ValueError('Grounding DINO prompt was truncated or mis-tokenized')
        scores = torch.stack([logits[:, i+1:j].amax(1)
                              for i, j in zip(bounds, bounds[1:])], dim=1)
        score, label = scores.max(1)
        boxes = box_convert(outputs.pred_boxes[0].cpu(), 'cxcywh', 'xyxy')
        boxes = clip_boxes_to_image(boxes * torch.tensor(image.size * 2),
                                    (image.height, image.width))
        rows = []
        # Suppress competing detections *before* discarding background prompts.
        for i in nms(boxes, score, self.cfg['nms_iou']):
            if score[i] < threshold:
                break
            box = boxes[i]
            if origin is not None:
                # Discard truncated proposals along the crop border.
                if min(box[0], box[1], image.width-box[2], image.height-box[3]) < 2:
                    continue
                box = box + torch.tensor(origin * 2)
            index = int(label[i])
            rows.append(dict(category=list(prompts)[index], prompt=phrases[index],
                             box=box.tolist(), score=float(score[i]),
                             view='tray' if origin is not None else 'full'))
        return rows

    @torch.inference_mode()
    def infer(self, image, output):
        start = time.perf_counter()
        cfg = self.cfg
        path = Path(output)
        path.mkdir(exist_ok=False, parents=True)
        rgb = Image.open(image).convert('RGB')
        rows = self.boxes(rgb, cfg['prompts'], cfg['box_threshold'])
        objects = cfg['objects']
        for name, spec in objects.items():
            tray = spec.get('rescan_tray')
            if not tray:
                continue
            # Zoom on model-detected trays to recover low-contrast cubes.
            for region in [r for r in rows if r['category'] == tray and
                           r['score'] >= cfg['tray_box_threshold']]:
                rect = tuple(round(v) for v in region['box'])
                prompts = {name: 'small '+cfg['prompts'][name], tray: 'large '+cfg['prompts'][tray]}
                rows.extend(self.boxes(rgb.crop(rect), prompts, cfg['rescan_threshold'], rect[:2]))
        keep = []
        if rows:
            boxes = torch.tensor([r['box'] for r in rows])
            scores = torch.tensor([r['score'] for r in rows])
            keep = [rows[int(i)] for i in nms(boxes, scores, cfg['nms_iou'])
                    if rows[int(i)]['category'] in objects]
        detected = time.perf_counter()
        predictions = []
        if keep:
            inputs = self.sam_processor(images=rgb, input_boxes=[[r['box'] for r in keep]],
                                        return_tensors='pt').to('cuda')
            result = self.sam(**inputs, multimask_output=False)
            masks = self.sam_processor.post_process_masks(
                result.pred_masks.cpu(), inputs.original_sizes.cpu())[0][:, 0].numpy()
            quality = result.iou_scores.flatten().tolist()
            for i, (row, mask, iou) in enumerate(zip(keep, masks, quality, strict=True)):
                row['sam_iou'] = iou
                if iou < cfg['min_sam_iou'] or not mask.any():
                    row['rejected'] = 'low_quality_mask'
                    continue
                name = f'mask-{i:03d}.png'
                Image.fromarray(mask.astype(np.uint8)*255).save(path / name)
                predictions.append(dict(**row, mask=name, pixels=int(mask.sum()),
                                        size_m=objects[row['category']]['size_m']))
        report = dict(models=self.models, prompts=cfg['prompts'], image_sha256=digest(Path(image)),
                      image_size=rgb.size, detections=rows, instances=predictions,
                      detection_s=detected-start, segmentation_s=time.perf_counter()-detected)
        (path / 'predictions.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--stream', action='store_true')
    parser.add_argument('--image', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.stream and not (args.image and args.output):
        parser.error('Supply --image and --output or --stream')
    engine = GroundedSAM(args.config)
    if args.stream:
        for request in sys.stdin:
            engine.infer(**json.loads(request))
            print('READY', flush=True)
    else:
        result = engine.infer(args.image, args.output)
        print(json.dumps(result['instances']))


if __name__ == '__main__':
    main()
