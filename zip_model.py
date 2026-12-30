"""Zip dist/model and write its checksum into model_release.json.

    python zip_model.py model-1
"""

import argparse
import json
import zipfile

from get_model import PACKAGE, ROOT, checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", help="name of the GitHub release that will hold the zip file")
    args = parser.parse_args()
    with zipfile.ZipFile(PACKAGE, "w", zipfile.ZIP_DEFLATED) as packed:
        for path in sorted((PACKAGE.parent / "model").iterdir()):
            packed.write(path, path.name)
    record = {"release": args.release, "sha256": checksum(PACKAGE)}
    (ROOT / "model_release.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(PACKAGE, f"{PACKAGE.stat().st_size / 1e6:.1f} MB", record["sha256"])


if __name__ == "__main__":
    main()
