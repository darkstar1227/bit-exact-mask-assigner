"""Replay dumped real pair_overlaps inputs (here: from probe.py --mode capture): per-call time (CUDA events) and peak memory for original / #27435 / patch.

Arms run interleaved, with the arm order rotated every round; report min and median over rounds (the GPU is shared, so
min is the reliable figure). Peak = max_memory_allocated increase over the allocation before the call, from a separate
pass per arm after empty_cache. Every timed output is compared bit for bit with the original and asserted equal.
usage (via run.sh base): python replay.py --dumps DIR --fix_tal tal.py --patch pair_overlaps_patch.py --out F.json
[--rounds 20]"""

import argparse
import json
import statistics
from contextlib import nullcontext
from pathlib import Path

import torch

import common

ap = argparse.ArgumentParser()
for k in ("dumps", "fix_tal", "patch", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--rounds", type=int, default=20)
a = ap.parse_args()

from ultralytics.utils import tal  # noqa: E402

FIX, PN = common.load_fix(a.fix_tal), common.load_patch(a.patch)
ARMS = ("original", "fix27435", "patch")
res = []
for f in sorted(Path(a.dumps).glob("call*.pt")):
    d = torch.load(f, weights_only=False)
    gpu = lambda x: tuple(gpu(y) for y in x) if isinstance(x, tuple) else x.cuda()
    args = list(gpu(tuple(d["args"])))
    args[-1] = args[-1].to(getattr(torch, d["gt_dtype"].split(".")[-1]))
    args = tuple(args)
    s = d["state"]
    objs = {}
    for name, cls in (("original", tal.SegTaskAlignedAssigner), ("fix27435", FIX.SegTaskAlignedAssigner)):
        o = cls(**{k: s[k] for k in ("topk", "topk2", "num_classes", "alpha", "beta", "stride", "eps")})
        o.bs, o.n_max_boxes = s["bs"], s["n_max_boxes"]
        objs[name] = o
    fns = {
        "original": lambda: tal.SegTaskAlignedAssigner.pair_overlaps(objs["original"], *args),
        "fix27435": lambda: FIX.SegTaskAlignedAssigner.pair_overlaps(objs["fix27435"], *args),
        "patch": lambda: PN.pair_overlaps(objs["original"], *args),
    }
    ctx = (lambda: torch.autocast("cuda")) if d["autocast"] else nullcontext
    with ctx():
        ref = fns["original"]()
        _, route, cnt = common.probe_route(PN, fns["patch"])
    smi0 = common.smi()
    ms, eq = {n: [] for n in ARMS}, {n: True for n in ARMS}
    for rnd in range(a.rounds + 2):  # two warm-up rounds
        order = ARMS[rnd % 3 :] + ARMS[: rnd % 3]
        for n in order:
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            with ctx():
                e0.record()
                o = fns[n]()
                e1.record()
            torch.cuda.synchronize()
            if rnd >= 2:
                ms[n].append(e0.elapsed_time(e1))
            eq[n] &= common.same_bits(o, ref) and torch.equal(o, ref)
            del o
    peak = {}
    for n in ARMS:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with ctx():
            o = fns[n]()
        torch.cuda.synchronize()
        peak[n] = (torch.cuda.max_memory_allocated() - base) / 2**20
        del o
    r = dict(file=f.name, **{k: d["rec"][k] for k in ("phase", "topk", "bs", "n_max_boxes", "gt_slots", "grid", "pairs")},
             autocast=d["autocast"], route=route, route_counts=cnt, equal=eq,
             min_ms={n: min(v) for n, v in ms.items()}, median_ms={n: statistics.median(v) for n, v in ms.items()},
             peak_mib=peak, smi_before=smi0, smi_after=common.smi())
    assert all(eq.values()), (f.name, eq)  # bit equality with the original is required in every run
    res.append(r)
    print(f.name, route, "pairs", r["pairs"], " ".join(f"{n}: {r['min_ms'][n]:.2f}/{r['median_ms'][n]:.2f}ms "
          f"{peak[n]:.0f}MiB eq={eq[n]}" for n in ARMS), flush=True)
    del d, args, ref
json.dump(res, open(a.out, "w"), indent=1)
