"""One real segmentation training run (the `yolo segment train` code path, via YOLO().train) for train_ab.py.

The ultralytics package comes from the PYTHONPATH tree of the arm; at start the worker asserts that ultralytics is
imported from that tree and that its tal.py has the sha256 recorded in MANIFEST.json (so the timed code is the
unmodified tal.py of the arm). Harness additions, identical in every arm and without host reads in the hot path:
  - on_train_batch_start timestamps (s/it = time between consecutive batch starts within an epoch);
  - a thin wrapper around SegTaskAlignedAssigner.pair_overlaps that records two CUDA events per call (resolved after
    a device sync at epoch end and every --resolve_every iterations, which are then excluded from s/it), the route
    label from the module's own log when it keeps one (route-logging PR copy / rec TRACE, host values only), and,
    during the warm-up iterations only, a GPU clone of the output (copied to the host at the end) for the cross-arm
    bit-identity check;
  - an nvidia-smi poller thread (own process memory peak, other compute processes seen).
usage: (env PYTHONPATH=<bundle>/trees/<tree>) python train_worker.py --arm A --tree T --data D.yaml --weights W.pt
       --amp 1 --out_dir DIR [--epochs 5] [--imgsz 640] [--batch 8] [--workers 4] [--seed 0] [--warmup_it 10]
       [--inject variant.py[:flags]] [--fraction 1.0] [--device 0]
"""

import argparse
import csv
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import torch

from common import B, Arm, bind, dump_json, manifest, sha256, smi_apps, smi_snapshot

ap = argparse.ArgumentParser()
for k in ("arm", "tree", "data", "weights", "out_dir"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--amp", type=int, default=1)
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--warmup_it", type=int, default=10)
ap.add_argument("--resolve_every", type=int, default=200)
ap.add_argument("--inject", default="")
ap.add_argument("--fraction", type=float, default=1.0)
ap.add_argument("--device", default="0")
ap.add_argument("--val", type=int, default=1)
ap.add_argument("--keep_weights", type=int, default=0)
a = ap.parse_args()
out = Path(a.out_dir).resolve()
out.mkdir(parents=True, exist_ok=True)

import ultralytics  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import tal  # noqa: E402

tree_root = (Path(a.tree) if os.path.isabs(a.tree) else B / "trees" / a.tree).resolve()
assert Path(ultralytics.__file__).resolve().is_relative_to(tree_root), f"ultralytics not from {tree_root}"
tal_sha = sha256(tal.__file__)
std = tree_root.parent == (B / "trees").resolve()
want = manifest().get("tree_tal_sha256", {}).get(tree_root.name) if std else None  # None for variant trees
assert want in (None, tal_sha), f"tal.py sha256 {tal_sha} != manifest {want}"
cuda = torch.cuda.is_available() and a.device != "cpu"

orig = tal.SegTaskAlignedAssigner.pair_overlaps
inj = None
if a.inject:
    path, _, fl = a.inject.partition(":")
    inj = Arm(a.arm, path, tal, {k: True for k in fl.split("+") if k} if fl else None)
    if inj.kind == "tal":  # tal-like file with flags: call its method on a shallow same-state instance of its class
        def _cast(obj, cls=inj.cls):
            new = cls.__new__(cls)
            new.__dict__ = obj.__dict__
            return new

        inj.fn = lambda self, *xs: inj.cls.pair_overlaps(_cast(self), *xs)
log_mod = inj.mod if inj else tal
routes_src = "ROUTES" if hasattr(log_mod, "ROUTES") else "TRACE" if hasattr(log_mod, "TRACE") else ""

st = dict(it=-1, phase="setup", epoch=0)
calls, pending, saved, iters, resolve_its = [], [], [], [], set()


def route_now():
    if not routes_src:
        return ""
    buf = getattr(log_mod, routes_src)
    if routes_src == "ROUTES":
        from common import route_label

        lab = "/".join(route_label(r) for r in buf)
    else:
        lab = "/".join(buf)
    buf.clear()
    return lab


def wrapped(*args, **kwargs):
    self, xs = bind(*args, **kwargs)
    if cuda:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
    o = inj.fn(self, *xs) if inj else orig(self, *xs)
    if cuda:
        e1.record()
    rec = dict(i=len(calls), it=st["it"], epoch=st["epoch"], phase=st["phase"], topk=int(self.topk),
               bs=int(self.bs), n_max_boxes=int(self.n_max_boxes), pairs=int(xs[0][0].numel()), route=route_now())
    calls.append(rec)
    if cuda:
        pending.append((rec, e0, e1))
    if st["phase"] == "train" and st["it"] < a.warmup_it:
        saved.append((rec["i"], o.detach().clone()))
    return o


tal.SegTaskAlignedAssigner.pair_overlaps = wrapped


def resolve():
    if cuda:
        torch.cuda.synchronize()
    for rec, e0, e1 in pending:
        rec["ms"] = e0.elapsed_time(e1)
    pending.clear()


smi = dict(own_peak_mib=None, others=set(), samples=0)
stop = threading.Event()


def poll():
    me = os.getpid()
    while not stop.is_set():
        for pid, name, mib in smi_apps():
            if pid == me:
                if mib is not None:
                    smi["own_peak_mib"] = max(smi["own_peak_mib"] or 0, mib)
            else:
                smi["others"].add((pid, name))
        smi["samples"] += 1
        stop.wait(0.5)


if cuda:
    threading.Thread(target=poll, daemon=True).start()
model = YOLO(a.weights)


def b_start(tr):
    st.update(it=st["it"] + 1, phase="train", epoch=int(tr.epoch))
    iters.append(dict(it=st["it"], epoch=int(tr.epoch), t=time.perf_counter()))


def b_end(tr):
    st["phase"] = "other"
    if a.resolve_every and (st["it"] + 1) % a.resolve_every == 0:
        resolve()
        resolve_its.add(st["it"])


mem_epochs = []


def e_end(tr):
    resolve()
    if cuda:
        mem_epochs.append(dict(epoch=int(tr.epoch), max_alloc_mib=torch.cuda.max_memory_allocated() / 2**20,
                               max_reserved_mib=torch.cuda.max_memory_reserved() / 2**20))
    st["phase"] = "val"


def fe_end(tr):
    resolve()
    st["phase"] = "other"


for ev, f in (("on_train_batch_start", b_start), ("on_train_batch_end", b_end), ("on_train_epoch_end", e_end),
              ("on_fit_epoch_end", fe_end)):
    model.add_callback(ev, f)
smi0, t0 = smi_snapshot() if cuda else {}, time.time()
model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, amp=bool(a.amp), workers=a.workers,
            seed=a.seed, deterministic=True, plots=False, val=bool(a.val), device=a.device, project=str(out.parent),
            name=out.name, exist_ok=True, fraction=a.fraction, verbose=False)
t_train = time.time() - t0
resolve()
stop.set()

# s/it between consecutive batch starts of the same epoch, warm-up and resolve iterations excluded
dts = []
for x, y in zip(iters, iters[1:]):
    if x["epoch"] == y["epoch"] and x["it"] >= a.warmup_it and x["it"] not in resolve_its:
        dts.append(y["t"] - x["t"])
med = lambda v: sorted(v)[len(v) // 2] if v else None
tr_calls = [c for c in calls if c["phase"] == "train" and c["it"] >= a.warmup_it and "ms" in c]
by_route = {}
for c in tr_calls:
    by_route.setdefault(c["route"] or "n/a", []).append(c["ms"])
torch.save([(i, o.cpu()) for i, o in saved], out / "warmup_outputs.pt")


def digest(sd):
    h = hashlib.sha256()
    for k, v in sorted(sd.items()):
        if isinstance(v, torch.Tensor):
            h.update(k.encode())
            h.update(str(v.dtype).encode())
            h.update(v.detach().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


wd = out / "weights"
w_hash = {}
for w in ("last.pt", "best.pt"):
    if (wd / w).exists():
        ck = torch.load(wd / w, map_location="cpu", weights_only=False)
        net = ck["ema"] if ck.get("ema") is not None else ck["model"]
        w_hash[w] = digest(net.state_dict())
        if not a.keep_weights:
            (wd / w).unlink()
res_csv = list(csv.DictReader(open(out / "results.csv"))) if (out / "results.csv").exists() else []
metrics = {k: float(v) for k, v in (getattr(model.trainer, "metrics", None) or {}).items()
           if isinstance(v, (int, float))}
r = dict(arm=a.arm, tree=tree_root.name, amp=a.amp, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
         seed=a.seed, fraction=a.fraction, warmup_it=a.warmup_it, inject=Path(a.inject.split(":")[0]).name if a.inject
         else "", ultralytics_version=ultralytics.__version__, tal_sha256=tal_sha, torch=torch.__version__,
         gpu=torch.cuda.get_device_name() if cuda else "cpu", train_seconds=t_train, iterations=len(iters),
         timed_iterations=len(dts), s_per_it_median=med(dts), s_per_it_mean=sum(dts) / len(dts) if dts else None,
         s_per_it_min=min(dts) if dts else None,
         torch_max_alloc_mib=max((m["max_alloc_mib"] for m in mem_epochs), default=None),
         torch_max_reserved_mib=max((m["max_reserved_mib"] for m in mem_epochs), default=None),
         torch_max_alloc_end_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
         smi_own_peak_mib=smi["own_peak_mib"], smi_samples=smi["samples"],
         other_gpu_processes_seen=sorted(map(list, smi["others"])), gpu_shared=bool(smi["others"]),
         allow_busy=os.environ.get("ALLOW_BUSY", "0") == "1", calls_total=len(calls),
         calls_train_timed=len(tr_calls), call_ms_median_train=med([c["ms"] for c in tr_calls]),
         call_ms_sum_train_per_it=(sum(c["ms"] for c in tr_calls) / max(1, len({c["it"] for c in tr_calls}))),
         call_ms_by_route={k: dict(n=len(v), median=med(v), min=min(v)) for k, v in by_route.items()},
         route_log=routes_src, warmup_outputs_saved=len(saved), weights_sha256=w_hash, final_metrics=metrics,
         results_csv=res_csv, mem_epochs=mem_epochs, smi_before=smi0, smi_after=smi_snapshot() if cuda else {})
dump_json(r, out / "result.json")
dump_json(dict(iters=iters, calls=calls), out / "timeline.json")
print("TRAIN_RESULT", json.dumps({k: r[k] for k in ("arm", "amp", "s_per_it_median", "torch_max_alloc_mib",
                                                     "torch_max_reserved_mib", "smi_own_peak_mib", "call_ms_median_train",
                                                     "gpu_shared")}))
