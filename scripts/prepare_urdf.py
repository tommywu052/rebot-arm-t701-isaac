"""Generate a sim derivative; leave upstream URDF and meshes untouched."""
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def prepare():
    source = ROOT / "external/reBot-Arm-T701-SDK-main/T701-HT_URDF/urdf/T701-HT-gripper.urdf"
    if not source.exists():
        raise FileNotFoundError("Run python scripts/fetch_assets.py first")
    tree = ET.parse(source)
    tree.getroot().set("name", "T701_sim")
    for mesh in tree.findall(".//mesh"):
        mesh.set("filename", (source.parent / mesh.get("filename")).resolve().as_posix())
        if not Path(mesh.get("filename")).exists():
            raise FileNotFoundError(mesh.get("filename"))
    for joint in tree.findall("joint"):
        limit = joint.find("limit")
        if joint.get("type") == "prismatic":
            limit.set("effort", "30")
            limit.set("velocity", ".08")
        elif limit is not None:
            limit.set("velocity", "1.0")
    output = ROOT / "outputs/assets/T701_sim.urdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    contents = ET.tostring(tree.getroot(), encoding="utf-8", xml_declaration=True)
    if output.exists() and output.read_bytes() == contents:
        return output
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".t701-urdf-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(contents)
            stream.close()
            temporary.replace(output)
        finally:
            if not stream.closed:
                stream.close()
            temporary.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    print(prepare())
