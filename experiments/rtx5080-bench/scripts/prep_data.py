"""Prepare datasets inside the bundle work dir (no network unless --coco_download is given).

coco128:  unzip assets/coco128-seg.zip (shipped in the bundle, sha256 checked against MANIFEST.json) into
          <work>/datasets/ and write <work>/data/coco128-seg.yaml with an absolute path (names from the main tree).
coco:     write <work>/data/coco-seg.yaml for an existing Ultralytics-layout COCO root with segment labels
          (images/{train2017,val2017}, labels/{train2017,val2017}, train2017.txt, val2017.txt), given by --coco_root.
          With --coco_download the main tree's own coco.yaml download script fetches it into --coco_root
          (labels-segments zip + train2017.zip 19 GB + val2017.zip 1 GB, per the comments in that yaml).
usage: python prep_data.py WORK coco128 | python prep_data.py WORK coco --coco_root DIR [--coco_download]
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from common import B, manifest
from ultralytics.utils import YAML  # Ultralytics' own YAML reader/writer (no PyYAML needed)

ap = argparse.ArgumentParser()
ap.add_argument("work")
ap.add_argument("which", choices=["coco128", "coco"])
ap.add_argument("--coco_root", default="")
ap.add_argument("--coco_download", action="store_true")
a = ap.parse_args()
work = Path(a.work).resolve()
(work / "data").mkdir(parents=True, exist_ok=True)
ds_cfg = B / "trees/main/ultralytics/cfg/datasets"

if a.which == "coco128":
    z = B / "assets/coco128-seg.zip"
    want = manifest().get("assets", {}).get(z.name, {}).get("sha256")
    got = hashlib.sha256(z.read_bytes()).hexdigest()
    assert want in (None, got), f"{z.name} sha256 mismatch"
    root = work / "datasets"
    if not (root / "coco128-seg/images/train2017").is_dir():
        root.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(z).extractall(root)
    cfg = YAML.load(ds_cfg / "coco128-seg.yaml")
    cfg.pop("download", None)
    cfg["path"] = str(root / "coco128-seg")
    out = work / "data/coco128-seg.yaml"
    n = len(list((root / "coco128-seg/images/train2017").glob("*.jpg")))
else:
    assert a.coco_root, "--coco_root is required"
    root = Path(a.coco_root).resolve()
    cfg = YAML.load(ds_cfg / "coco.yaml")
    script = cfg.pop("download")
    cfg["path"] = str(root)
    if a.coco_download:  # same code Ultralytics would run on first use, with the path made absolute
        exec(script, {"yaml": dict(cfg)})
    for s in ("train2017", "val2017"):
        assert (root / "images" / s).is_dir() and (root / "labels" / s).is_dir(), f"missing {s} under {root}"
    out = work / "data/coco-seg.yaml"
    n = len(list((root / "images/train2017").glob("*.jpg")))
YAML.save(out, cfg)
print("DATA", json.dumps(dict(yaml=out.name, train_images=n)))
