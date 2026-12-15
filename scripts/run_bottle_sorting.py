"""Mesh-free T701 bottle experiment. Run with Isaac Sim python.bat."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--seed', type=int, required=True)
parser.add_argument('--yaw', type=float, help='Force a boundary test angle in degrees, default uniform ±90')
parser.add_argument('--mixed',action='store_true',help='Bottle and one Oreo carton, shared shallow tray')
parser.add_argument('--headless', action='store_true')
parser.add_argument('--sdk-port', type=int, default=18712)
parser.add_argument('--capture-only', action='store_true')
a = parser.parse_args()
out = a.output.resolve()
out.mkdir(parents=True,exist_ok=False)
start = time.monotonic()
report = dict(status='running', seed=a.seed, capture_only=a.capture_only,
              object_mesh=False, foundationpose=False, physical_attachment=False,
              depth_source='simulated D435i aligned depth', phases=[])
def save(label):
    report.update(stage=label, elapsed_s=time.monotonic()-start)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('BOTTLE', label, flush=True)
save('startup')
os.environ['T701_SDK_PORT'] = str(a.sdk_port)
sys.argv = ['run_dual_isaac.py','--scene','snack-boxes','--gr00t-mode','expert',
            '--planner','direct','--planning-pipeline','cumotion','--seed',str(a.seed),
            '--output',str(out/'scene-setup')]+(['--headless'] if a.headless else [])
spec = importlib.util.spec_from_file_location('t701_scene',ROOT/'scripts/run_dual_isaac.py')
scene = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scene)
app = scene.app
planner = recorder = None
try:
    import numpy as np
    from PIL import Image
    from isaacsim.core.simulation_manager import SimulationManager
    from t701_pick.isaac_scene import sensor, wrist_sensor
    from t701_pick.dual_plan import SIDES
    from t701_pick.bottle_scene import populate
    from t701_pick.bottle_grasp import basket_geometry
    basket = basket_geometry(mixed=a.mixed)
    report.update(mixed=a.mixed,foundationpose='Oreo only' if a.mixed else False)
    def initialize(stage):
        global actor, fixture, oreo
        actor, fixture = populate(stage,a.seed,basket,a.yaw)
        fixture['random_yaw']=a.yaw is None
        if a.mixed:
            from t701_pick.bottle_scene import add_oreo
            oreo=add_oreo(stage,ROOT)
    scene.scene_initializer = initialize
    (stage, _, _, _, _, _, _, robot, indices, fingers, initial_q, command,
     set_command, timeline, _) = scene.setup_scene()
    assert not any(arm.metadata['hardware_initialized'] for arm in scene.arms.values())
    report.update(fixture_for_evaluation=fixture,basket=basket)
    head,k,optical = sensor('/World/D435i/Left',[.07,0.,.90],[.32,0.,.1],(720,960))
    overview,ko,overview_pose = sensor('/World/BottleOverview',[1.13,-.83,.94],[.21,-.12,.255],
                                       (960,1280),focal_length=23.)
    bodies = {p.GetName(): p for p in stage.Traverse()}
    cameras = dict(overview=overview,head=head)
    for s in SIDES:
        cameras[s] = wrist_sensor(stage,bodies[s[0]+'_joint7_link'],(480,640),30.,depth=True)
    def tick():
        robot.set_dof_position_targets(command)
        app.update()
    def frame(cam, channel='rgb'):
        return cam.get_data(channel)[0].numpy()
    def frames():
        return {key:frame(cam)[...,:3].copy() for key,cam in cameras.items()}
    save('capture')
    for _ in range(100):
        tick()
    cap = out/'capture'
    cap.mkdir()
    first = frames()
    for key,img in first.items():
        Image.fromarray(img).save(cap/(key+'.png'))
    np.savez_compressed(cap/'observation.npz',rgb=first['head'],K=k,world_from_optical=optical,
                        depth_m=frame(head,'distance_to_image_plane').squeeze(),
                        overview_K=ko,overview_pose=overview_pose)
    if a.capture_only:
        report['status']='captured'
    else:
        from t701_pick.bottle_run import run
        run(globals())
    save('complete')
except Exception:
    report.update(status='failed',error=traceback.format_exc())
    traceback.print_exc()
    save(report['stage'])
finally:
    if recorder is not None:
        recorder.close()
    if planner is not None:
        planner.close()
    for arm in scene.arms.values():
        arm.close()
    app.close()
