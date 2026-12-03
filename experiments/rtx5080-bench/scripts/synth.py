"""Synthetic pair_overlaps workloads: verbatim copy of the generator in the sync study's proto/common.py
(itself the generator of experiments/synthetic-percall/scripts/bench.py: same kinds, seeds and shapes)."""
import torch


def mv(x, dev):
    return tuple(mv(i, dev) for i in x) if isinstance(x, tuple) else x.to(dev)


# Synthetic generator of experiments/synthetic-percall/scripts/bench.py (same kinds, seeds and shapes)
KINDS = {"small": ((10, 40), (10, 60)), "large": ((5, 60), (100, 600)), "medium": ((2, 6), (120, 440)),
         "mixed": None, "huge": None, "few": ((1, 3), (20, 200))}


def gen(kind, bs, imgsz, seed, dev):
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
        objs.append(sides / 4)
    G = max(len(o) for o in objs)
    P = max(1, min(40, na // G))
    gtb, gm = torch.zeros(bs, G, 4), torch.zeros(bs, G, mh, mw)
    pdb = torch.zeros(bs, na, 4)
    pdb[..., 2:] = 4 * R(bs, na, 2)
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
    args = (ind, gtb, pdb, R(bs, na, 1), torch.zeros(bs, G, 1), torch.randn(bs, na, 32, generator=g),
            torch.ones(bs, 1), torch.randn(bs, 32, mh, mw, generator=g), gm.bool())
    state = dict(topk=10, num_classes=1, alpha=0.5, beta=6.0, eps=1e-9, bs=bs, n_max_boxes=G)
    return dict(state=state, args=mv(args, dev))
