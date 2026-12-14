"""Fetch an upstream snapshot without changing vendor source or motor firmware."""
from pathlib import Path
import hashlib
import json
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "0f6c6ed090e2ebfa4c8dbd51dbf4ab2493cc0c51"
URL = f"https://codeload.github.com/Seeed-Projects/reBot-Arm-T701-SDK/zip/{COMMIT}"
EXPECTED_SHA256 = "4407935d8f090a995bbe0f435e8ed1d76ded19ce3b6e7b0721ff33b309a5024e"


def main():
    folder = ROOT / "external"
    folder.mkdir(exist_ok=True)
    archive = folder / "t701-sdk-0f6c6ed.zip"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    if archive_hash != EXPECTED_SHA256:
        raise ValueError("Upstream snapshot changed. Review it and update EXPECTED_SHA256, or restore the tested archive.")
    destination = folder / "reBot-Arm-T701-SDK-main"
    if not destination.exists():
        with zipfile.ZipFile(archive) as source:
            for info in source.infolist():
                relative = Path(*Path(info.filename).parts[1:])
                target = (destination / relative).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError("Unsafe archive path")
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(source.read(info))
    # Also verify a pre-existing extraction instead of silently adopting stale files.
    with zipfile.ZipFile(archive) as source:
        for info in source.infolist():
            if not info.is_dir():
                target = destination.joinpath(*Path(info.filename).parts[1:])
                if not target.exists() or hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(source.read(info)).digest():
                    raise ValueError(f"Extracted asset differs from the pinned snapshot: {target}")
    manifest = {"url": URL, "commit": COMMIT, "sha256": archive_hash,
                "source": str(destination.relative_to(ROOT)),
                "license": "See external/reBot-Arm-T701-SDK-main/LICENSE"}
    (folder / "source.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

