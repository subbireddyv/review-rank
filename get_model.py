"""Download the model package that this version of the code belongs to, and verify it.

model_release.json names the GitHub release that holds the package and its checksum. An older
version of the code therefore always gets its own older model.
"""

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "dist" / "demo-model.zip"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_and_unpack(package, expected, target):
    if checksum(package) != expected:
        raise SystemExit(f"{package.name} does not have the checksum in model_release.json.")
    with zipfile.ZipFile(package) as packed:
        packed.extractall(target)


def main():
    wanted = json.loads((ROOT / "model_release.json").read_text(encoding="utf-8"))
    PACKAGE.parent.mkdir(exist_ok=True)
    if not PACKAGE.exists():
        subprocess.run(["gh", "release", "download", wanted["release"], "--pattern", PACKAGE.name,
                        "--dir", str(PACKAGE.parent)], check=True)
    verify_and_unpack(PACKAGE, wanted["sha256"], PACKAGE.parent / "model")


if __name__ == "__main__":
    main()
