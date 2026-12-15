"""Only model outputs can establish a class or an instance boundary."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from t701_pick import grounded


def calibration():
    return np.full((48,64),.8),np.array([[100.,0,32],[0,100.,24],[0,0,1]]),np.eye(4)


def test_bridge_forwards_only_rgb_and_output_directory(tmp_path):
    camera = grounded.GroundedCamera.__new__(grounded.GroundedCamera)
    camera.linux = str
    requests = []
    mask = np.zeros((48,64),dtype=np.uint8)
    mask[10:20,10:20] = 255

    def request(**job):
        requests.append(job)
        dest = Path(job['output'])
        dest.mkdir()
        Image.fromarray(mask).save(dest/'m.png')
        # The source frame is grayscale. Its class comes only from DINO.
        record = dict(category='green',score=.61,sam_iou=.94,pixels=100,mask='m.png',
                      view='full',box=[9,9,21,21],size_m=[.035]*3)
        image_hash = hashlib.sha256(Path(job['image']).read_bytes()).hexdigest()
        (dest/'predictions.json').write_text(json.dumps(dict(image_sha256=image_hash,
                                                              instances=[record])))

    camera.worker = SimpleNamespace(request=request)
    depth,k,optical = calibration()
    depth[12,12] = np.nan
    rgb = np.full((48,64,3),80,np.uint8)
    result = camera.observe(tmp_path,rgb,depth,k,optical)
    assert set(requests[0]) == {'image','output'}
    assert list(result) == ['green_01']
    np.testing.assert_array_equal(result['green_01']['mask'],mask>0)
    assert (tmp_path/'grounded/overlay.png').is_file()
    grounded.save_rgb(tmp_path,rgb+1)
    with pytest.raises(ValueError,match='different frame'):
        grounded.read_frame(tmp_path,depth,k,optical)


def test_no_custom_fallback_on_worker_failure(tmp_path):
    camera = grounded.GroundedCamera.__new__(grounded.GroundedCamera)
    camera.linux = str
    def fail(**job):
        raise RuntimeError('missing checkpoint')
    camera.worker = SimpleNamespace(request=fail)
    with pytest.raises(RuntimeError,match='missing checkpoint'):
        camera.observe(tmp_path, np.full((48,64,3),[255,255,0],np.uint8), *calibration())


def test_invalid_depth_or_shape_cannot_fabricate_a_pose():
    depth,k,optical = calibration()
    row = dict(category='oreo',mask=np.ones_like(depth, dtype=bool))
    with pytest.raises(ValueError,match='valid depth'):
        grounded.measure_instances([row], depth*0, k, optical)
    with pytest.raises(ValueError,match='registered'):
        grounded.measure_instances([row], depth[:20], k, optical)
    assert grounded.measure_instances([],depth,k,optical)=={}


def test_sorting_prompts_separate_props_from_objects():
    catalog = json.loads((grounded.ROOT/'config/grounded_sam2.json').read_text())
    assert set(catalog['objects']) == {'oreo','chips','green','yellow','red','blue'}
    for category, spec in catalog['objects'].items():
        assert category in catalog['prompts']
        assert len(spec['size_m'])==3 and min(spec['size_m'])>0
        if 'rescan_tray' in spec:
            assert spec['rescan_tray'] in catalog['prompts']
            assert spec['rescan_tray'] not in catalog['objects']
    assert not {'post','robot'} & catalog['objects'].keys()
