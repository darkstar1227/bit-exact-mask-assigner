"""Capture real SegTaskAlignedAssigner.pair_overlaps inputs from a training run (untimed; main tree on PYTHONPATH).

Adapted from the sync study's proto/capture.py: keyword-safe hook, fixed seed/workers, gt dtype kept, step index.
The hook copies the inputs to the host (this run is never used for timing). Training calls only (val=False).
usage: python capture.py --data D.yaml --weights W.pt --amp 1 --out cap_amp1.pt [--max_calls 64] [--epochs 4]
"""

import argparse
import json

import torch

from common import bind

ap = argparse.ArgumentParser()
for k in ("data", "weights", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--amp", type=int, default=1)
ap.add_argument("--max_calls", type=int, default=64)
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--fraction", type=float, default=1.0)
ap.add_argument("--device", default="0")
ap.add_argument("--project", default="runs_capture")
a = ap.parse_args()

import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import tal  # noqa: E402

orig = tal.SegTaskAlignedAssigner.pair_overlaps
cap, st = [], {"it": -1}


def cpu(x):
    return tuple(cpu(i) for i in x) if isinstance(x, tuple) else x.detach().cpu()


def hook(*args, **kwargs):
    self, xs = bind(*args, **kwargs)
    if len(cap) < a.max_calls:
        state = {k: getattr(self, k) for k in ("topk", "num_classes", "alpha", "beta", "eps", "bs", "n_max_boxes")}
        dev = xs[-1].device.type
        ac = torch.is_autocast_enabled(dev) if dev != "cpu" else torch.is_autocast_cpu_enabled()
        cap.append(dict(state=state, args=cpu(xs), autocast=ac, gt_dtype=str(xs[-1].dtype), it=st["it"]))
    return orig(self, *xs)


tal.SegTaskAlignedAssigner.pair_overlaps = hook
model = YOLO(a.weights)
model.add_callback("on_train_batch_start", lambda tr: st.update(it=st["it"] + 1))


def stop_when_full(tr):
    if len(cap) >= a.max_calls:
        tr.stop = True  # end after this epoch


model.add_callback("on_train_epoch_end", stop_when_full)
model.train(data=a.data, imgsz=a.imgsz, batch=a.batch, epochs=a.epochs, amp=bool(a.amp), workers=a.workers, val=False,
            plots=False, device=a.device, project=a.project, name=f"cap_amp{a.amp}", exist_ok=True, seed=0,
            deterministic=True, fraction=a.fraction, verbose=False)
torch.save(cap, a.out)
info = dict(captured=len(cap), autocast={c["autocast"] for c in cap}, gt_dtypes={c["gt_dtype"] for c in cap},
            steps=len({c["it"] for c in cap}), ultralytics_file=ultralytics.__file__)
print("CAPTURED", json.dumps(info, default=str))
