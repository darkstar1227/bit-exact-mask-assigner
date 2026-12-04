"""Host synchronizations per pair_overlaps call: original, #27435, previous patch file, final patch file.

Counts come from one torch.profiler pass per arm and case after one warm-up call: cudaStreamSynchronize (host waits for
the stream), cudaDeviceSynchronize, cudaLaunchKernel, ATen ops and aten::item. Every arm's output is compared bitwise
with the original. The route of each patch file is read with the COCO experiment's probe (crop_mask / bmm /
repeat_interleave markers). Cases: replay dumps of real COCO training calls (from percall.py) and synthetic workloads
(generator of experiments/synthetic-percall/scripts/bench.py, seed 0, bool gt masks).
usage (via run.sh base): python sync_counts.py --fix_tal TAL --patch NEW --prev OLD --out F.json
       [--dumps DIR[,DIR...]] [--synth kind:imgsz:batch:amp[,...]]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

import common

ap = argparse.ArgumentParser()
for k in ("fix_tal", "patch", "prev", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--dumps", default="")
ap.add_argument("--synth", default="")
a = ap.parse_args()

import ultralytics  # noqa: E402
from ultralytics.utils import tal  # noqa: E402

FIX, PN = common.load_fix(a.fix_tal), common.load_patch(a.patch)
PV = common.load_patch(a.prev)  # second module object of the same name; both stay referenced
ARMS = ("original", "fix27435", "prev", "final")


KINDS = {  # (count range, side range in image px)
    "small": ((10, 40), (10, 60)),
    "large": ((5, 60), (100, 600)),
    "medium": ((2, 6), (120, 440)),
    "mixed": None,
    "huge": None,
    "tiny": ((330, 330), (8, 20)),
}


def gen(kind, bs, imgsz, seed):
    g = torch.Generator().manual_seed(seed)

    def R(*s):
        return torch.rand(*s, generator=g)

    mh = mw = imgsz // 4
    na = int(8400 * (imgsz / 640) ** 2)
    objs = []
    for _ in range(bs):
        if kind == "mixed":
            sides = torch.cat([10 + 20 * R(50), 500 + 120 * R(2)])
        elif kind == "huge":
            sides = torch.tensor([float(imgsz)])
        else:
            (n0, n1), (s0, s1) = KINDS[kind]
            n = int(R(1) * (n1 - n0 + 1)) + n0
            sides = s0 + (s1 - s0) * R(n)
        objs.append(sides / 4)  # prototype pixels
    G = max(len(o) for o in objs)
    P = max(1, min(40, na // G))
    gtb, gm = torch.zeros(bs, G, 4), torch.zeros(bs, G, mh, mw)
    pdb = torch.zeros(bs, na, 4)
    pdb[..., 2:] = 4 * R(bs, na, 2)  # tiny filler boxes
    bi, gi_, ai = [], [], []
    ys, xs = torch.meshgrid(torch.arange(mh) + 0.5, torch.arange(mw) + 0.5, indexing="ij")
    for b, o in enumerate(objs):
        perm = torch.randperm(na, generator=g)[: len(o) * P]
        for k, s in enumerate(o):
            w, h = s * (0.7 + 0.3 * float(R(1))), s * (0.7 + 0.3 * float(R(1)))
            if kind == "huge":
                w = h = s
            cx = w / 2 + (mw - w) * float(R(1)) if kind != "huge" else torch.tensor(mw / 2)
            cy = h / 2 + (mh - h) * float(R(1)) if kind != "huge" else torch.tensor(mh / 2)
            gtb[b, k] = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            gm[b, k] = (((xs - cx) / (w / 2)) ** 2 + ((ys - cy) / (h / 2)) ** 2 <= 1).float()
            jit = (R(P, 2) - 0.5) * 0.2 * torch.stack([w, h])
            sc = 0.8 + 0.45 * R(P, 2)
            ctr, sz = torch.stack([cx, cy]) + jit, torch.stack([w, h]) * sc
            idx = perm[k * P : (k + 1) * P]
            pdb[b, idx] = torch.cat([ctr - sz / 2, ctr + sz / 2], -1)
            bi += [b] * P
            gi_ += [k] * P
            ai += idx.tolist()
    ind = tuple(torch.tensor(v) for v in (bi, gi_, ai))
    args = (
        ind,
        gtb,
        pdb,
        R(bs, na, 1),
        torch.zeros(bs, G, 1),
        torch.randn(bs, na, 32, generator=g),
        torch.ones(bs, 1),
        torch.randn(bs, 32, mh, mw, generator=g),
        gm,
    )

    def mv(x):
        return tuple(mv(i) for i in x) if isinstance(x, tuple) else x.to("cuda")

    return mv(args), G


def make(cls, s):
    o = cls(**{k: s[k] for k in ("topk", "topk2", "num_classes", "alpha", "beta", "stride", "eps") if k in s})
    o.bs, o.n_max_boxes = s["bs"], s["n_max_boxes"]
    return o


def cases():
    for d in filter(None, a.dumps.split(",")):
        for f in sorted(Path(d).glob("call*.pt")):
            x = torch.load(f, weights_only=False)
            args = list(tuple(t.cuda() if not isinstance(t, tuple) else tuple(u.cuda() for u in t) for t in x["args"]))
            args[-1] = args[-1].to(getattr(torch, x["gt_dtype"].split(".")[-1]))
            yield f"{Path(d).parent.name}/{f.name}", x["state"], tuple(args), x["autocast"]
    for spec in filter(None, a.synth.split(",")):
        kind, sz, bs, amp = spec.split(":")
        args, G = gen(kind, int(bs), int(sz), 0)
        args = (*args[:-1], args[-1].bool())
        st = dict(topk=10, num_classes=1, alpha=0.5, beta=6.0, eps=1e-9, bs=int(bs), n_max_boxes=G)
        yield f"synth/{kind}_{sz}_b{bs}_amp{amp}", st, args, bool(int(amp))


def counts(fn):
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    c = collections.Counter()
    for e in p.events():
        if e.name.startswith("aten::"):
            c["aten"] += 1
            c["item"] += e.name == "aten::item"
        elif e.name in ("cudaLaunchKernel", "cudaStreamSynchronize", "cudaDeviceSynchronize"):
            c[e.name] += 1
    c["cudaDeviceSynchronize"] -= 1  # the explicit synchronize() inside the profiled block
    return dict(
        stream_syncs=c["cudaStreamSynchronize"],
        device_syncs=c["cudaDeviceSynchronize"],
        launches=c["cudaLaunchKernel"],
        aten=c["aten"],
        item=c["item"],
    )


rows = []
for name, s, args, ac in cases():
    o_orig, o_fix = make(tal.SegTaskAlignedAssigner, s), make(FIX.SegTaskAlignedAssigner, s)
    fns = {
        "original": lambda: tal.SegTaskAlignedAssigner.pair_overlaps(o_orig, *args),
        "fix27435": lambda: FIX.SegTaskAlignedAssigner.pair_overlaps(o_fix, *args),
        "prev": lambda: PV.pair_overlaps(o_orig, *args),
        "final": lambda: PN.pair_overlaps(o_orig, *args),
    }
    ctx = (lambda: torch.autocast("cuda")) if ac else nullcontext
    with ctx():
        ref = fns["original"]()
        _, route, _ = common.probe_route(PN, fns["final"])
        _, route_prev, _ = common.probe_route(PV, fns["prev"])
        eq = {n: common.same_bits(fns[n](), ref) for n in ARMS}
        cnt = {}
        for n in ARMS:
            fns[n]()  # warm-up
            cnt[n] = counts(fns[n])
    rows.append(dict(case=name, autocast=ac, route=route, route_prev=route_prev, equal=eq, counts=cnt))
    print(
        f"{name:40s} amp={int(ac)} route={route:14s} eq={all(eq.values())} syncs "
        + " ".join(f"{n}={cnt[n]['stream_syncs']}" for n in ARMS)
        + " | aten "
        + " ".join(f"{n}={cnt[n]['aten']}" for n in ARMS),
        flush=True,
    )

summ = {}
for key in sorted({(r["route"], r["autocast"]) for r in rows}):
    rr = [r for r in rows if (r["route"], r["autocast"]) == key]
    summ[f"{key[0]} amp{int(key[1])}"] = dict(
        cases=len(rr),
        all_equal=all(all(r["equal"].values()) for r in rr),
        median_stream_syncs={n: statistics.median(r["counts"][n]["stream_syncs"] for r in rr) for n in ARMS},
        range_stream_syncs={
            n: [min(r["counts"][n]["stream_syncs"] for r in rr), max(r["counts"][n]["stream_syncs"] for r in rr)]
            for n in ARMS
        },
        median_aten={n: statistics.median(r["counts"][n]["aten"] for r in rr) for n in ARMS},
        median_launches={n: statistics.median(r["counts"][n]["launches"] for r in rr) for n in ARMS},
        max_item={n: max(r["counts"][n]["item"] for r in rr) for n in ARMS},
        max_device_syncs={n: max(r["counts"][n]["device_syncs"] for r in rr) for n in ARMS},
    )
for k, v in summ.items():
    print("SUMMARY", k, json.dumps(v))


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


meta = dict(
    ultralytics=ultralytics.__version__,
    torch=torch.__version__,
    gpu=torch.cuda.get_device_name(),
    patch_sha256_16=sha16(a.patch),
    prev_sha256_16=sha16(a.prev),
    fix_tal_sha256_16=sha16(a.fix_tal),
    tal_sha256_16=sha16(tal.__file__),
)
json.dump({"meta": meta, "summary": summ, "rows": rows}, open(a.out, "w"), indent=1)
