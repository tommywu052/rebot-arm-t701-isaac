"""Render three static studio views of the corrected USD; no hardware or IK."""
from pathlib import Path
import sys
import json
import xml.etree.ElementTree as ET
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting"})
import numpy as np
import omni.usd
import omni.timeline
from scipy.spatial.transform import Rotation
from PIL import Image
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics
from isaacsim.core.experimental.utils.stage import create_new_stage, add_reference_to_stage
from t701_pick.appearance import build_colored_asset
from t701_pick.isaac_scene import sensor, box

output = ROOT / "outputs/appearance"
output.mkdir(parents=True, exist_ok=True)
try:
    asset = build_colored_asset((ROOT / "outputs/assets/usd-dual/path.txt").read_text().strip())
    create_new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    robot = add_reference_to_stage(usd_path=str(asset), path="/World/T701")
    stage.GetPrimAtPath("/World/T701").GetVariantSets().GetVariantSet("Physics").SetVariantSelection("none")
    light = UsdLux.DomeLight.Define(stage, "/World/StudioLight")
    light.CreateIntensityAttr(900.)
    box(stage, "/World/Floor", [0, 0, -.026], [200., 200., .05], [.78, .80, .78])
    # Only the preview scene is posed; the deliverable asset retains its URDF defaults.
    document = ET.parse(ROOT / "external/reBot-Arm-T701-SDK-main/T701-HT_URDF/urdf/T701-HT-gripper.urdf").getroot()
    angles = {f"A_{side}_joint{i}_link": value for side in ("l", "r")
              for i, value in enumerate([.30, 0., 0., -1.87, 0., 0., np.pi / 2], 1)}
    for joint in document.findall("joint"):
        child = joint.find("child").get("link")
        candidates = [p for p in stage.Traverse() if p.GetName() == child and not p.IsInstance()
                      and p.GetParent().GetName() != child and p.GetTypeName() == "Xform"]
        if len(candidates) != 1:
            raise RuntimeError(f"Ambiguous link {child}: {len(candidates)}")
        origin = joint.find("origin")
        transform = np.eye(4)
        transform[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        transform[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        if joint.get("type") == "revolute":
            transform[:3, :3] = transform[:3, :3] @ Rotation.from_rotvec(axis * angles[joint.get("name")]).as_matrix()
        else:
            transform[:3, 3] += axis * (.025 if joint.get("name").endswith("A") else -.025)
        xform = UsdGeom.Xformable(candidates[0])
        xform.ClearXformOpOrder()
        xform.AddTransformOp(opSuffix="referencePose").Set(Gf.Matrix4d(transform.T.tolist()))
    cameras = {
        "front": sensor("/World/CameraFront", [1.10, 0., .55], [.10, 0., .33], (750, 1000), focal_length=22.)[0],
        "three_quarter": sensor("/World/CameraAngle", [.85, -.60, .72], [.16, 0., .40], (750, 1000), focal_length=30.)[0],
        "opposite": sensor("/World/CameraOther", [.85, .60, .72], [.16, 0., .40], (750, 1000), focal_length=30.)[0],
    }
    omni.timeline.get_timeline_interface().play()
    for _ in range(100):
        app.update()
    for name, camera in cameras.items():
        frame, _ = camera.get_data("rgb")
        Image.fromarray(frame.numpy()[..., :3]).save(output / f"T701_{name}.png")
    stage.Export(str(output / "preview_scene.usda"))
    (output / "asset.json").write_text(json.dumps({"asset": str(asset), "views": list(cameras)}, indent=2))
    print("APPEARANCE_RENDER_COMPLETE", str(asset), flush=True)
finally:
    app.close()
