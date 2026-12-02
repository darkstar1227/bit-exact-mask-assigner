"""Build image lists and data yamls from COCO val2017 in Ultralytics layout (<root>/images/val2017, <root>/labels/val2017).

The sorted val2017 file list is split: the first N_TRAIN images are the training subset, the last N_VAL the validation
subset (disjoint). Small lists for the per-call runs are taken from the start of each subset. This is an equality and
speed test, not an accuracy benchmark. usage: python prep_data.py <coco_root> <coco.yaml from the tree> <out_dir>
                                                   [n_train=4000] [n_val=1000] [pc_train=256] [pc_val=64]"""

import json
import sys
from pathlib import Path

import yaml

root, names_yaml, out = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve()
n_train, n_val, pc_train, pc_val = (int(x) for x in (sys.argv[4:] + ["4000", "1000", "256", "64"][len(sys.argv[4:]) :]))
names = yaml.safe_load(open(names_yaml))["names"]
imgs = sorted((root / "images" / "val2017").glob("*.jpg"))
assert len(imgs) >= n_train + n_val, len(imgs)
out.mkdir(parents=True, exist_ok=True)


def stats(lst):
    n_lab = n_inst = 0
    for p in lst:
        lab = root / "labels" / "val2017" / (p.stem + ".txt")
        if lab.exists():
            k = sum(1 for line in open(lab) if line.strip())
            n_lab += k > 0
            n_inst += k
    return {"images": len(lst), "first": lst[0].name, "last": lst[-1].name, "images_with_labels": n_lab, "instances": n_inst}


splits = {"train": imgs[:n_train], "val": imgs[-n_val:], "pc_train": imgs[:pc_train], "pc_val": imgs[-n_val:][:pc_val]}
info = {}
for k, lst in splits.items():
    (out / f"{k}.txt").write_text("".join(f"{p}\n" for p in lst))
    info[k] = stats(lst)
for name, tr, va in (("e2e", "train", "val"), ("percall", "pc_train", "pc_val")):
    yaml.safe_dump({"path": str(out), "train": f"{tr}.txt", "val": f"{va}.txt", "names": names}, open(out / f"{name}.yaml", "w"))
info["total_val2017_images"] = len(imgs)
json.dump(info, open(out / "subsets.json", "w"), indent=1)
print(json.dumps(info, indent=1))
