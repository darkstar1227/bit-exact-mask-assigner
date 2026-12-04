"""COCO size classes of the synthetic workloads' ground-truth masks (paper: workload definitions).

The generator below is copied from experiments/pass10-5080-2026-12-04/coco/syn/bench.py (KINDS and gen, unchanged
except that tensors stay on the CPU). Area of a ground-truth mask in input pixels = mask pixels on the prototype grid
x 16 (grid stride 4). COCO classes: small < 32^2, medium < 96^2, large otherwise.
usage: python workload_areas.py <out.json> [--imgsz 640] [--batch 8] [--seeds 0-9]
"""
import argparse
import json

import torch

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--seeds", default="0-9")
a = ap.parse_args()
s0, s1 = (int(x) for x in a.seeds.split("-"))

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

    return args, G




res = {}
for kind in KINDS:
    cnt = {"small": 0, "medium": 0, "large": 0}
    sub = {"small": 0, "medium": 0, "large": 0}  # mixed: the 50 small objects only (sides 10-30 px)
    for seed in range(s0, s1 + 1):
        args, G = gen(kind, a.batch, a.imgsz, seed)
        gtb, gm = args[1], args[8]
        area = gm.sum((-1, -2)) * 16
        valid = (gtb[..., 2] > gtb[..., 0])
        for b in range(a.batch):
            for k in range(G):
                if not valid[b, k]:
                    continue
                v = float(area[b, k])
                c = "small" if v < 32**2 else "medium" if v < 96**2 else "large"
                cnt[c] += 1
                if kind == "mixed" and k < 50:
                    sub[c] += 1
    n = sum(cnt.values())
    res[kind] = {"instances": n, "counts": cnt, "percent": {c: round(100 * v / n, 1) for c, v in cnt.items()}}
    if kind == "mixed":
        res[kind]["first50_counts"] = sub
    print(kind, json.dumps(res[kind]), flush=True)
json.dump({"meta": {"imgsz": a.imgsz, "batch": a.batch, "seeds": a.seeds, "torch": torch.__version__},
           "kinds": res}, open(a.out, "w"), indent=1)
