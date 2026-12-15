"""Host bridge for the RGB-only Grounding DINO → SAM 2.1 worker."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/run_grounded_sam2.py'


class GroundedCamera:
    """Keep the models loaded between the initial observation and each release."""
    def __init__(self, output, home, linux):
        from t701_pick.live_mapping import Worker
        self.linux = linux
        self.worker = Worker(home, '/t701-grounded/.venv/bin/python', SCRIPT, linux, output)

    def observe(self, folder, rgb, depth, k, optical):
        image = save_rgb(folder, rgb)
        self.worker.request(image=self.linux(image), output=self.linux(folder / 'grounded'))
        return read_frame(folder, depth, k, optical)

    def close(self):
        self.worker.close()


def save_rgb(folder, rgb):
    frame = np.asarray(rgb)[..., :3]
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError('Expected an RGB uint8 frame')
    image = folder / 'grounded_rgb.png'
    Image.fromarray(frame).save(image)
    return image


def measure_instances(predictions, depth, k, optical):
    """Depth only supplies a 3D association center AFTER each class and mask are fixed."""
    depth = np.asarray(depth).squeeze()
    if depth.ndim != 2:
        raise ValueError('Expected registered optical Z')
    rows = []
    for pred in predictions:
        mask = np.asarray(pred['mask'], dtype=bool)
        if mask.shape != depth.shape:
            raise ValueError('SAM2 mask is not registered with the depth frame')
        v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
        if len(v) < 25:
            raise ValueError('Not enough valid depth for ' + pred['category'])
        z = depth[v, u]
        xyz = np.stack(((u-k[0,2])*z/k[0,0], (v-k[1,2])*z/k[1,1], z), axis=-1)
        xyz = xyz @ optical[:3,:3].T + optical[:3,3]
        rows.append(dict(pred, mask=mask, center_measured=np.median(xyz, axis=0),
                         pixels=int(mask.sum())))
    result, counts = {}, {}
    for row in sorted(rows, key=lambda r: (r['category'], abs(r['center_measured'][1]),
                                           r['center_measured'][0])):
        cat = row['category']
        counts[cat] = counts.get(cat, 0) + 1
        result[f'{cat}_{counts[cat]:02d}'] = row
    return result


def read_frame(folder, depth, k, optical, allowed=None):
    base = folder / 'grounded'
    report = json.loads((base / 'predictions.json').read_text(encoding='utf8'))
    path = folder / 'grounded_rgb.png'
    if hashlib.sha256(path.read_bytes()).hexdigest() != report['image_sha256']:
        raise ValueError('Model output belongs to a different frame')
    predictions = []
    for row in report['instances']:
        if allowed is not None and row['category'] not in allowed:
            continue
        mask = np.asarray(Image.open(base / row['mask']).convert('L')) > 0
        if int(mask.sum()) != row['pixels']:
            raise ValueError('Corrupted SAM2 mask')
        predictions.append(dict(row, mask=mask))
    instances = measure_instances(predictions, depth, k, optical)
    annotated = draw_instances(Image.open(path).convert('RGB'), instances)
    annotated.save(base / 'overlay.png')
    summary = {name: {key: row[key] for key in ('category','score','sam_iou','pixels','box','view')}
               for name, row in instances.items()}
    (base / 'instances.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    return instances


def draw_instances(image, instances):
    # Display palette only. No pixel value feeds back into a label or a mask.
    palette = {'oreo':'#74D9FF', 'chips':'#FFAE52', 'yellow':'#FFF367',
               'green':'#8EE97A', 'red':'#FF7474', 'blue':'#88ACFF'}
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if os.name == 'nt'
                                  else 'DejaVuSans-Bold.ttf', 13)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(image, 'RGBA')
    occupied = [(r['box'][0], r['box'][2], r['box'][1], r['box'][3])
                for r in instances.values()]
    labels = []
    for name, row in instances.items():
        color = palette.get(row['category'], '#DDDDDD')
        image.paste(color, (0, 0, *image.size), Image.fromarray(row['mask'].astype(np.uint8)*85))
        x, y, right, bottom = [round(v) for v in row['box']]
        draw.rectangle((x,y,right,bottom), outline=color, width=2)
        text = f"{name}  {row['score']:.2f}"
        width = round(draw.textlength(text, font=font))+10
        left = max(0, min(image.width-width, (x+right-width)//2))
        options = (t for gap in range(4, image.height, 20) for t in (y-18-gap, bottom+gap))
        top = next((t for t in options if 0 <= t <= image.height-20 and
                    not any(left < b and left+width > a and t < d and t+18 > c
                            for a,b,c,d in occupied)), max(0,y-20))
        occupied.append((left,left+width,top,top+18))
        labels.append((left, top, width, text, color))
        draw.line(((x+right)//2,top+18 if top < y else top,
                   (x+right)//2,y if top < y else bottom), fill=color, width=1)
    for left, top, width, text, color in labels:
        draw.rounded_rectangle((left,top,left+width,top+18), radius=3, fill='#12191EED')
        draw.text((left+5,top+1), text, fill=color, font=font)
    return image


def single_frame(rgb, depth, k, optical, *, folder=None, allowed=None):
    """One-shot entry point for the two-carton workflows and standalone callers."""
    if folder is None:
        with tempfile.TemporaryDirectory() as temp:
            return single_frame(rgb, depth, k, optical, folder=Path(temp), allowed=allowed)
    folder = Path(folder).resolve()
    folder.mkdir(exist_ok=True, parents=True)
    image = save_rgb(folder, rgb)
    if os.name == 'nt':
        prefix = ['wsl', '-d', 'Ubuntu-22.04', '--']
        home = subprocess.check_output(prefix+['printenv','HOME'], text=True).strip()
        def convert(path):
            return subprocess.check_output(prefix+['wslpath','-u',path.as_posix()], text=True).strip()
    else:
        prefix, home, convert = [], str(Path.home()), str
    subprocess.run(prefix + [home + '/t701-grounded/.venv/bin/python', convert(SCRIPT),
                             '--image', convert(image), '--output', convert(folder / 'grounded')],
                   stdout=subprocess.DEVNULL, check=True)
    return read_frame(folder, depth, k, optical, allowed)
