"""Reference white/lime/black USD appearance, authored on visual faces only."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

PALETTE = {
    "white": ((.91, .925, .91), .30, .0),
    "green": ((.17, .55, .060), .30, .0),
    "black": ((.008, .010, .009), .34, .0),
    "metal": ((.57, .60, .62), .25, .8),
}
REVISION = "white-lime-black-v6"


def face_components(points, faces):
    """Join shared STL edges without modifying any authored vertex or index."""
    _, vertices = np.unique(np.round(points, 8), axis=0, return_inverse=True)
    triangles = vertices[faces]
    edges = np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    face_ids = np.repeat(np.arange(len(faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    sorted_edges = edges[order]
    starts = np.r_[0, np.flatnonzero(np.any(sorted_edges[1:] != sorted_edges[:-1], axis=1)) + 1]
    counts = np.diff(np.r_[starts, len(edges)])
    # Non-manifold shared edges can belong to two touching CAD solids. Do not
    # merge those solids into one material region.
    paired = starts[counts == 2]
    first, second = face_ids[order[paired]], face_ids[order[paired + 1]]
    graph = coo_matrix((np.ones(len(first)), (first, second)), shape=(len(faces), len(faces)))
    count, labels = connected_components(graph, directed=False)
    triangles = points[faces]
    lower, upper = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(lower, labels, triangles.min(axis=1))
    np.maximum.at(upper, labels, triangles.max(axis=1))
    return labels, lower, upper


def classify_faces(name, points, faces):
    """CAD-specific regions identified from the supplied physical color reference."""
    names = list(PALETTE)
    white, green, black, metal = range(4)
    names.append("shoulder_ring")
    labels, lower, upper = face_components(points, faces)
    span = upper - lower
    group_colors = np.full(len(lower), white, dtype=np.int32)
    # Small separate screws, bearings and fasteners remain exposed metal.
    group_colors[(span.max(axis=1) < .026) & (span.prod(axis=1) < 3e-6)] = metal
    centers = points[faces].mean(axis=1)
    if name == "base_link":
        # The outer rounded head frame and the inner white face are distinct solids.
        frame = (lower[:, 0] > .059) & (lower[:, 2] > .507) & (lower[:, 2] < .513) & (upper[:, 2] > .593) & (span[:, 1] > .15)
        eyes = (lower[:, 0] > .085) & (lower[:, 2] > .525) & (upper[:, 2] < .570) & (span[:, 1] < .020) & (span[:, 2] > .025)
        mouth = (lower[:, 0] > .060) & (lower[:, 2] > .410) & (upper[:, 2] < .450) & (span[:, 1] > .080)
        group_colors[frame], group_colors[eyes | mouth] = green, black
        colors = group_colors[labels]
        radius = np.hypot(centers[:, 0], centers[:, 2] - .513)
        collar = (np.abs(centers[:, 1]) > .088) & (np.abs(centers[:, 1]) < .101) & (radius > .043) & (radius < .052)
        colors[collar] = green
        colors[centers[:, 2] < .008] = metal
    elif "gripper" in name:
        # Both jaw bodies and pads are black; the slide/base stays metal.
        group_colors[:] = metal
        group_colors[(upper[:, 0] > .075) & (lower[:, 0] > .006)] = black
        colors = group_colors[labels]
    elif "joint7" in name:
        group_colors[:] = metal
        shell = (lower[:, 0] < -.020) & (upper[:, 0] > .080) & (span[:, 1] > .040) & (span[:, 2] > .080)
        camera = (upper[:, 2] > .075) & (lower[:, 0] > .060)
        group_colors[shell], group_colors[camera] = green, black
        colors = group_colors[labels]
    else:
        if "joint2" in name or "joint6" in name:
            group_colors[:] = metal
        colors = group_colors[labels]
        if "joint1" in name:
            y_center = .059 if name.startswith("l_") else -.059
            radius = np.hypot(centers[:, 1] - y_center, centers[:, 2])
            triangles = points[faces]
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            front_cap = (centers[:, 0] > .040) & (radius < .053) & (normals[:, 0] > .45)
            colors[front_cap] = 4
        if "joint5" in name:
            radius = np.hypot(centers[:, 0], centers[:, 1])
            ring = (centers[:, 2] > -.004) & (centers[:, 2] < .002) & (radius > .043)
            colors[ring] = green
    return {names[index]: np.flatnonzero(colors == index) for index in range(5)}


def shoulder_ring_material(stage, path, folder):
    """Analytic annulus texture avoids jagged color boundaries on STL fan faces."""
    from PIL import Image
    y, x = np.mgrid[:1024, :1024]
    radius = np.hypot((x + .5) / 1024 - .5, (y + .5) / 1024 - .5)
    alpha = np.minimum(np.clip((radius - .330) * 1024, 0, 1), np.clip((.455 - radius) * 1024, 0, 1))
    white, green = np.array(PALETTE["white"][0]), np.array(PALETTE["green"][0])
    linear = white[None, None] * (1 - alpha[..., None]) + green[None, None] * alpha[..., None]
    srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    Image.fromarray(np.uint8(np.clip(srgb, 0, 1) * 255)).save(folder / "shoulder_ring.png")
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path.AppendChild("Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.30)
    reader = UsdShade.Shader.Define(stage, path.AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, path.AppendChild("Texture"))
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./shoulder_ring.png"))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def build_colored_asset(source, output=None):
    source = Path(source).resolve()
    token = hashlib.sha256((source.as_posix() + REVISION).encode()).hexdigest()[:10]
    destination = Path(output) if output else source.parents[2] / "appearance" / token / "T701_reference_colors.usda"
    destination = destination.resolve()
    if destination.exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    original = Usd.Stage.Open(str(source))
    original_root = original.GetDefaultPrim().GetPath()
    stage = Usd.Stage.CreateNew(str(destination))
    root = stage.DefinePrim(original_root, "Xform")
    root.GetReferences().AddReference(os.path.relpath(source, destination.parent).replace("\\", "/"))
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    # Deinstance the 19 visual containers only. Guide/collision instances stay intact.
    visual_parents = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputePurpose() != "guide":
            visual_parents.append(prim.GetParent().GetPath())
    for path in visual_parents:
        stage.OverridePrim(path).SetInstanceable(False)
    materials = {}
    for name, (color, roughness, metallic) in PALETTE.items():
        path = original_root.AppendPath("ReferenceLooks/" + name)
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path.AppendChild("Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[name] = material
    materials["shoulder_ring"] = shoulder_ring_material(stage, original_root.AppendPath("ReferenceLooks/shoulder_ring"), destination.parent)
    report = {"source": str(source), "asset": str(destination), "revision": REVISION, "meshes": []}
    for prim in list(stage.Traverse()):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputePurpose() == "guide":
            continue
        mesh = UsdGeom.Mesh(prim)
        if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
            raise ValueError("Expected triangular STL geometry")
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        groups = classify_faces(prim.GetName(), points, faces)
        if "joint1_link" in prim.GetName():
            y_center = .059 if prim.GetName().startswith("l_") else -.059
            face_points = points[faces].reshape(-1, 3)
            uv = np.column_stack(((face_points[:, 1] - y_center) / .10 + .5, face_points[:, 2] / .10 + .5))
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(Vt.Vec2fArray(uv.tolist()))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials["white"])
        UsdGeom.Subset.SetFamilyType(mesh, "materialBind", UsdGeom.Tokens.partition)
        for color, indices in groups.items():
            if len(indices):
                subset = UsdGeom.Subset.Define(stage, prim.GetPath().AppendChild("Reference_" + color))
                subset.CreateElementTypeAttr(UsdGeom.Tokens.face)
                subset.CreateFamilyNameAttr("materialBind")
                subset.CreateIndicesAttr(Vt.IntArray(indices.tolist()))
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(materials[color])
        report["meshes"].append({"path": str(prim.GetPath()), "faces": len(faces),
                                  "material_faces": {key: len(value) for key, value in groups.items()}})
    root.SetCustomDataByKey("referenceAppearance", REVISION)
    stage.GetRootLayer().Save()
    destination.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return destination
