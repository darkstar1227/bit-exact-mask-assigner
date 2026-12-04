"""Per-call peak memory and route of pair_overlaps inside a real training run, training AND validation-loss calls.

Answers: which call sets the peak extra memory of main and of the PR, and which route the PR takes on that call.
The hook runs every listed arm on the same inputs inside the running training (so free memory, and the index-buffer
budget the PR derives from it, are the real ones), in alternating order, and returns main's result, so training is
main's training. Per arm and call: peak extra memory = max_memory_allocated during the call - memory_allocated
before it (torch.cuda.reset_peak_memory_stats before each arm). Route labels come from the route-logging copy
(arms/tal_<arm>_routes.py), run after the timed arms; it is never used for memory. `bits` = the PR's
_index_bits(device) at that call (log2 of the index buffer budget, 23..27). `files` = the image file names of the
batch (from the batch dict passed to the model's loss), so a peak call can be matched across machines by its inputs.

usage: python peak_in_training.py --data D.yaml --weights W.pt --amp 0 --arms main,v3 --out peak_amp0.json
       [--epochs 1] [--imgsz 640] [--batch 8] [--workers 4] [--device 0]
"""

import argparse
import json
import time
from pathlib import Path

import torch

from common import ARMS_DIR, Arm, bind, route_label, same_bits

ap = argparse.ArgumentParser()
for k in ("data", "weights", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--amp", type=int, default=0)
ap.add_argument("--arms", default="main,v3")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--device", default="0")
ap.add_argument("--project", default="runs_peak")
a = ap.parse_args()

from ultralytics import YOLO  # noqa: E402
from ultralytics.nn import tasks  # noqa: E402
from ultralytics.utils import tal  # noqa: E402

names = a.arms.split(",")
assert names[0] == "main", "main first: its result is returned to the training"
main = Arm("main", ARMS_DIR / "tal_main.py")
arms = {"main": main, **{n: Arm(n, ARMS_DIR / f"tal_{n}.py", main.mod) for n in names[1:]}}
routes = {n: Arm(f"{n}_routes", ARMS_DIR / f"tal_{n}_routes.py", main.mod) for n in names[1:]}
orig = tal.SegTaskAlignedAssigner.pair_overlaps
rows, st = [], {"phase": "train", "it": -1, "vit": -1, "files": []}
_model_loss = tasks.BaseModel.loss


def loss_with_files(self, batch, preds=None):
    """Record the image files of the batch whose loss (and so whose assigner calls) follows; training and validation."""
    st["files"] = [Path(f).name for f in batch.get("im_file", [])]
    return _model_loss(self, batch, preds)


tasks.BaseModel.loss = loss_with_files


def peak_of(arm, A, xs, dev):
    torch.cuda.synchronize(dev)
    base = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    out = arm(A, xs)
    torch.cuda.synchronize(dev)
    return out, (torch.cuda.max_memory_allocated(dev) - base) / 2**20


def hook(*args, **kwargs):
    self, xs = bind(*args, **kwargs)
    dev = xs[-1].device
    state = {k: getattr(self, k) for k in ("topk", "num_classes", "alpha", "beta", "eps", "bs", "n_max_boxes")}
    order = names if len(rows) % 2 == 0 else [names[0], *names[:0:-1]]  # main first always; others alternate
    outs, peaks = {}, {}
    for n in order:
        outs[n], peaks[n] = peak_of(arms[n], arms[n].make(state), xs, dev)
    rec = dict(phase=st["phase"], it=st["it"] if st["phase"] == "train" else st["vit"], bs=state["bs"],
               n_max_boxes=state["n_max_boxes"], grid=list(xs[7].shape[-2:]), files=list(st["files"]),
               autocast=torch.is_autocast_enabled("cuda"), peak_mib=peaks,
               equal={n: same_bits(outs["main"], outs[n]) for n in names[1:]}, route={}, route_record={}, bits={})
    for n, ra in routes.items():
        ra.drain_route()
        ra(ra.make(state), xs)
        lab, recs = ra.drain_route()
        rec["route"][n] = lab or "?"
        r0 = recs[0] if recs else {}
        rec["route_record"][n] = {k: r0.get(k) for k in ("route", "reason", "K", "N", "npx", "work", "G", "dtype",
                                                         "chunks")}
        if hasattr(arms[n].mod, "_index_bits"):
            rec["bits"][n] = arms[n].mod._index_bits(dev)
    rows.append(rec)
    return outs["main"]


tal.SegTaskAlignedAssigner.pair_overlaps = hook
model = YOLO(a.weights)
model.add_callback("on_train_batch_start", lambda tr: st.update(phase="train", it=st["it"] + 1))
model.add_callback("on_val_start", lambda v: st.update(phase="val", vit=-1))
model.add_callback("on_val_batch_start", lambda v: st.update(vit=st["vit"] + 1))
model.add_callback("on_val_end", lambda v: st.update(phase="train"))
t0 = time.time()
model.train(data=a.data, imgsz=a.imgsz, batch=a.batch, epochs=a.epochs, amp=bool(a.amp), workers=a.workers, val=True,
            plots=False, device=a.device, project=a.project, name=f"peak_amp{a.amp}", exist_ok=True, seed=0,
            deterministic=True, verbose=False)
summary = {}
for n in names:
    top = max(rows, key=lambda r: r["peak_mib"][n])
    summary[n] = dict(max_peak_mib=round(top["peak_mib"][n], 2), at=dict(phase=top["phase"], it=top["it"],
                      bs=top["bs"], files=top["files"]), same_call_mib={m: round(top["peak_mib"][m], 2) for m in names},
                      route_at_peak={m: top["route"].get(m, "dense") for m in names[1:]})
for n in names[1:]:
    w = max(rows, key=lambda r: r["peak_mib"][n] - r["peak_mib"]["main"])
    summary[n]["worst_call_vs_main"] = dict(diff_mib=round(w["peak_mib"][n] - w["peak_mib"]["main"], 2),
                                            phase=w["phase"], it=w["it"], route=w["route"][n],
                                            main_mib=round(w["peak_mib"]["main"], 2), mib=round(w["peak_mib"][n], 2))
    summary[n]["routes"] = {}
    for r in rows:
        k = f"{r['phase']}:{r['route'][n]}"
        summary[n]["routes"][k] = summary[n]["routes"].get(k, 0) + 1
    summary[n]["mismatches"] = sum(not r["equal"][n] for r in rows)
res = dict(meta=dict(arms={n: arms[n].sha256 for n in names}, amp=a.amp, imgsz=a.imgsz, batch=a.batch,
                     epochs=a.epochs, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                     seconds=round(time.time() - t0, 1), calls=len(rows)), summary=summary, rows=rows)
json.dump(res, open(a.out, "w"), indent=1, default=str)
print("PEAK", json.dumps(summary, default=str))
