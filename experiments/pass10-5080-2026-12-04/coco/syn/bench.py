"""Per-call time and peak memory on synthetic workloads: original, #27435 one-line fix, final patch (Table tab:percall).

The workload generator is the one used for the earlier table (same kinds, seeds and shapes). Every timed call is first
checked bitwise against the original. Time: minimum over interleaved rounds (CUDA events); peak: increase of
max_memory_allocated over the allocation before the call.
usage (via ../../coco/scripts/run.sh base): python bench.py --fix_tal TAL --patch P --out F.json [--work ...] [--imgsz]
       [--batch] [--tiers 27] [--rounds 10] [--amp 1] [--gt bool]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os

import torch

os.environ["PAIR_OVERLAPS_PATCH"] = "0"
ap = argparse.ArgumentParser()
ap.add_argument("--fix_tal", required=True)
ap.add_argument("--patch", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--work", default="small,large,medium,mixed,huge")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--tiers", default="27")  # 23, 25, 27: forced free memory; 27 = the normal tier on this host
ap.add_argument("--rounds", type=int, default=10)
ap.add_argument("--amp", type=int, default=1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--gt", default="bool")
a = ap.parse_args()
dev = "cuda"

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
        return tuple(mv(i) for i in x) if isinstance(x, tuple) else x.to(dev)

    return mv(args), G


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


import ultralytics  # noqa: E402
from ultralytics.utils import tal  # noqa: E402

FIX, PN = load(a.fix_tal, "ultralytics.utils.tal_fix27435"), load(a.patch, "pair_overlaps_patch")  # package name: relative imports
ARMS = {
    "original": (tal.SegTaskAlignedAssigner, tal.SegTaskAlignedAssigner.pair_overlaps),
    "fix27435": (FIX.SegTaskAlignedAssigner, FIX.SegTaskAlignedAssigner.pair_overlaps),
    "final": (tal.SegTaskAlignedAssigner, PN.pair_overlaps),
}
real_info = torch.cuda.mem_get_info


def call(arm, args, G, amp):
    cls, fn = ARMS[arm]
    A = cls(topk=10, num_classes=1)
    A.bs, A.n_max_boxes = args[1].shape[0], G
    if amp:
        with torch.autocast("cuda"):
            return fn(A, *args)
    return fn(A, *args)


def tier(bits):
    if bits == 27:
        torch.cuda.mem_get_info = real_info
    else:
        free = {23: 0, 25: 0.35}[bits] * 2**30
        torch.cuda.mem_get_info = lambda d=None: (int(free), 100 * 2**30)


def same(x, y):
    return (
        x.dtype == y.dtype
        and x.shape == y.shape
        and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
    )


arms, amp, rows = list(ARMS), bool(a.amp), []
for kind in a.work.split(","):
    args, G = gen(kind, a.batch, a.imgsz, a.seed)
    if a.gt == "bool":
        args = (*args[:-1], args[-1].bool())
    sup = bool(PN._supported(args[7], args[2], args[6]))
    for bits in map(int, a.tiers.split(",")):
        tier(bits)
        ref = call("original", args, G, amp)
        eq = {arm: same(call(arm, args, G, amp), ref) for arm in arms}
        assert all(eq.values()), (kind, bits, eq)
        ts = {x: [] for x in arms}
        for rnd in range(a.rounds + 2):  # two warm-up rounds; order alternates
            for arm in arms if rnd % 2 == 0 else arms[::-1]:
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                e0.record()
                call(arm, args, G, amp)
                e1.record()
                torch.cuda.synchronize()
                if rnd >= 2:
                    ts[arm].append(e0.elapsed_time(e1))
        pk = {}
        for arm in arms:
            torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            call(arm, args, G, amp)
            torch.cuda.synchronize()
            pk[arm] = (torch.cuda.max_memory_allocated() - base) / 2**20
        tier(27)
        row = dict(
            work=kind, imgsz=a.imgsz, batch=a.batch, tier=bits, amp=int(amp), gt=a.gt, gt_slots=G, supported=sup,
            equal=eq, ms_min={x: min(ts[x]) for x in arms}, ms_median={x: sorted(ts[x])[len(ts[x]) // 2] for x in arms},
            peak_mib=pk,
        )
        rows.append(row)
        print(
            f"{kind:7s} b{a.batch} {a.imgsz} t{bits} amp{int(amp)} {a.gt} eq OK | "
            + " ".join(f"{x}:{row['ms_min'][x]:.1f}ms,{pk[x]:.0f}M" for x in arms),
            flush=True,
        )
meta = dict(
    ultralytics=ultralytics.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
    patch_sha256_16=sha16(a.patch), fix_tal_sha256_16=sha16(a.fix_tal), tal_sha256_16=sha16(tal.__file__),
    rounds=a.rounds,
)
json.dump({"meta": meta, "rows": rows}, open(a.out, "w"), indent=1)
