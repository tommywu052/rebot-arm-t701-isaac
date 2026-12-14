"""Build reference-color USD layers for both cached T701 simulation assets."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_pick.appearance import build_colored_asset
from pxr import Usd, UsdGeom
import os

for relative, entry_name in (("outputs/assets/usd-dual/path.txt", "T701_reference_colors.usda"),
                             ("outputs/assets/usd/import_path.txt", "T701_reference_colors_single.usda")):
    marker = ROOT / relative
    if marker.exists():
        asset = build_colored_asset(marker.read_text().strip())
        entry = ROOT / "outputs/assets" / entry_name
        stage = Usd.Stage.Open(str(entry)) if entry.exists() else Usd.Stage.CreateNew(str(entry))
        stage.GetRootLayer().Clear()
        root = stage.DefinePrim("/T701_sim", "Xform")
        root.GetReferences().AddReference(os.path.relpath(asset, entry.parent).replace("\\", "/"))
        stage.SetDefaultPrim(root)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        stage.GetRootLayer().Save()
        print(entry, flush=True)
