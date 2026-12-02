"""End-to-end training with the normal Ultralytics API, from pretrained weights, then a final val of best.pt.

Arms: base (8.4.220 original), fix (tree with the #27435 line), patch (base tree + `import pair_overlaps_patch`).
A callback (same in every arm, no effect on training math) logs per-iteration wall time and reserved/allocated memory.
Checkpoint tensors are hashed here (model weights in stored dtype, plus any other tensors the checkpoint keeps); the raw .pt file
hash is not used because the checkpoint stores a date. usage (via run.sh base|fix): python e2e_train.py --arm A
--model M.pt --data e2e.yaml --project DIR --name N [--patch pair_overlaps_patch.py] [--epochs 3] [--imgsz 640]
[--batch 8] [--close_mosaic 1] [--overlap 1]"""

import argparse
import hashlib
import importlib.util
import json
import time

import torch

ap = argparse.ArgumentParser()
for k in ("arm", "model", "data", "project", "name"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--patch", default="")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--close_mosaic", type=int, default=1)
ap.add_argument("--overlap", type=int, default=1)
a = ap.parse_args()

if a.arm == "patch":  # enable exactly as a user would: import before the model is built
    spec = importlib.util.spec_from_file_location("pair_overlaps_patch", a.patch)
    PN = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PN)
    _sup, SUP = PN._supported, {"calls": 0, "fallback": 0}  # count calls outside the supported domain (expected 0)

    def _count(*args):
        ok = _sup(*args)
        SUP["calls"], SUP["fallback"] = SUP["calls"] + 1, SUP["fallback"] + (not ok)
        return ok

    PN._supported = _count
import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import tal  # noqa: E402

mod = tal.SegTaskAlignedAssigner.pair_overlaps.__module__
tal_sha = hashlib.sha256(open(tal.__file__, "rb").read()).hexdigest()
print("ARM", a.arm, "ultralytics", ultralytics.__version__, "tal.py sha256", tal_sha, "pair_overlaps from", mod)
assert (mod == "pair_overlaps_patch") == (a.arm == "patch")

it = []
model = YOLO(a.model)
model.add_callback("on_train_batch_start", lambda tr: it.append({"t0": time.perf_counter()}))


def end(tr):
    torch.cuda.synchronize()
    it[-1].update(t1=time.perf_counter(), epoch=tr.epoch, reserved=torch.cuda.memory_reserved(),
                  max_alloc=torch.cuda.max_memory_allocated(), batch=int(tr.batch_size))


model.add_callback("on_train_batch_end", end)
t0 = time.time()
model.train(data=a.data, project=a.project, name=a.name, exist_ok=True, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
            workers=0, seed=0, deterministic=True, amp=True, overlap_mask=bool(a.overlap), close_mosaic=a.close_mosaic,
            plots=False, val=True, device=0, verbose=False)
t_train = time.time() - t0
run = f"{a.project}/{a.name}"
m = YOLO(f"{run}/weights/best.pt").val(data=a.data, imgsz=a.imgsz, batch=a.batch, workers=0, plots=False, device=0,
                                      project=a.project, name=a.name + "_val", exist_ok=True)


def tensors(x, pre=""):
    if isinstance(x, torch.Tensor):
        yield pre, x
    elif isinstance(x, dict):
        for k in sorted(x, key=str):
            yield from tensors(x[k], f"{pre}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from tensors(v, f"{pre}/{i}")


def digest(items):
    h, n = hashlib.sha256(), 0
    for k, v in items:
        h.update(k.encode())
        h.update(str(v.dtype).encode())
        h.update(v.detach().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
        n += v.numel()
    return h.hexdigest(), n


hashes = {}
for w in ("last.pt", "best.pt"):
    ck = torch.load(f"{run}/weights/{w}", map_location="cpu", weights_only=False)
    net = ck["ema"] if ck.get("ema") is not None else ck["model"]  # final checkpoints are stripped: weights in "model"
    hashes[w] = {
        "model_state_dict": digest(sorted(net.state_dict().items())),
        "other_tensors": digest(tensors({k: v for k, v in ck.items() if k not in ("model", "ema")})),
        "epoch": ck["epoch"],
    }
dts = [r["t1"] - r["t0"] for r in it if "t1" in r]
res = dict(arm=a.arm, model=a.model.split("/")[-1], epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, overlap=a.overlap,
           close_mosaic=a.close_mosaic, tal_sha256=tal_sha, pair_overlaps_module=mod,
           patch_calls=SUP["calls"] if a.arm == "patch" else None,
           patch_fallback_calls=SUP["fallback"] if a.arm == "patch" else None,
           final_val=dict(box_map50=float(m.box.map50), box_map=float(m.box.map), mask_map50=float(m.seg.map50),
                          mask_map=float(m.seg.map)),
           train_seconds=t_train, iterations=len(dts), batch_sizes=sorted({r.get("batch") for r in it}),
           s_per_it_median=sorted(dts)[len(dts) // 2], s_per_it_mean=sum(dts) / len(dts),
           reserved_first_mib=it[0]["reserved"] / 2**20, reserved_last_mib=it[-1]["reserved"] / 2**20,
           reserved_max_mib=max(r["reserved"] for r in it) / 2**20, max_alloc_last_mib=it[-1]["max_alloc"] / 2**20,
           hashes=hashes, torch=torch.__version__)
json.dump(res, open(f"{run}/final.json", "w"), indent=1)
json.dump(it, open(f"{run}/iters.json", "w"))
print("FINAL", json.dumps({k: res[k] for k in ("arm", "final_val", "s_per_it_median", "reserved_first_mib", "patch_fallback_calls",
                                               "reserved_last_mib", "train_seconds")}))
