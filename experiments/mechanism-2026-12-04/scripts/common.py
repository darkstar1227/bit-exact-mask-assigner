"""Shared helpers: synthetic cancellation-prone inputs, running an assigner method, bit-level comparison."""

from __future__ import annotations

import hashlib
import importlib.util
import os

import torch

os.environ["PAIR_OVERLAPS_PATCH"] = "0"  # load the patch module without monkeypatching the class


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gen(dev, bs, na, counts, mh, mw, cancel, boolgt, seed, nm=32, ng=24, extra=0, special=None):
    """Synthetic pair_overlaps inputs with exactly counts[i] distinct selected anchors in image i.

    cancel=True makes every logit cancel to rounding noise (the second half of the coefficients repeats the first half,
    the second half of the prototypes negates the first), so mask signs depend on the GEMM's rounding.
    """
    g = torch.Generator().manual_seed(seed)

    def R(*s):
        return torch.rand(*s, generator=g)

    xy = R(bs, na, 2) * torch.tensor([mw, mh]) * 0.7
    wh = R(bs, na, 2) * torch.tensor([mw, mh]) * 0.3 + 2
    pdb = torch.cat([xy, xy + wh], -1)
    proto = torch.randn(bs, nm, mh, mw, generator=g)
    coef = torch.randn(bs, na, nm, generator=g)
    if cancel:
        coef[..., nm // 2 :] = coef[..., : nm // 2]
        proto[:, nm // 2 :] = -proto[:, : nm // 2]
    if special == "cover":
        pdb[..., :] = torch.tensor([0, 0, mw, mh]) * torch.ones(1)
    if special == "overcover":
        pdb[..., :] = torch.tensor([-5, -5, mw + 9, mh + 9])
    if special == "nan":
        pdb[:, ::7, 0] = float("nan")
        pdb[:, 3::11, 2] = float("inf")
        pdb[:, 5::13, 1] = -float("inf")
    gm = torch.stack([R(ng + extra, mh, mw) > 0.5 for _ in range(bs)])
    bi, gi, ai = [], [], []
    for i, c in enumerate(counts):  # 30 anchors per ground truth, so each selects all its candidates (3 * topk = 30)
        bi.append(torch.full((c,), i))
        gi.append(torch.arange(c) // 30)
        ai.append(torch.randperm(na, generator=g)[:c])
    ind = (torch.cat(bi), torch.cat(gi), torch.cat(ai))
    gtb = pdb[:, :ng].clone() if na >= ng else pdb[:, :1].repeat(1, ng, 1)
    args = (
        ind,
        gtb,
        pdb,
        R(bs, na, 1),
        torch.zeros(bs, ng, 1),
        coef,
        torch.ones(bs, 1),
        proto,
        gm if boolgt else gm.float(),
    )

    def mv(x):
        return tuple(mv(i) for i in x) if isinstance(x, tuple) else x.to(dev)

    return mv(args), ng


def run(cls, fn, args, ng, amp, free):
    """Call fn as the method of a fresh assigner; free (bytes) overrides torch.cuda.mem_get_info to force a tier."""
    A = cls(topk=10, num_classes=1)
    A.bs, A.n_max_boxes = args[1].shape[0], ng
    real = torch.cuda.mem_get_info if torch.cuda.is_available() else None
    if free is not None:
        torch.cuda.mem_get_info = lambda d=None: (free, 1 << 40)
    try:
        if amp:
            with torch.autocast("cuda"):
                return fn(A, *args)
        return fn(A, *args)
    finally:
        if real is not None:
            torch.cuda.mem_get_info = real


def diff(a, b):
    """Bit-level comparison: dtype/shape match, differing elements and differing bits (via the integer view)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return {"equal": False, "why": f"{a.dtype}{tuple(a.shape)} vs {b.dtype}{tuple(b.shape)}"}
    it = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    x = a.contiguous().view(it) ^ b.contiguous().view(it)
    nbits = int(sum(((x >> k) & 1).sum().item() for k in range(8 * a.element_size())))
    return {
        "equal": bool((x == 0).all()),
        "elements_differ": int((x != 0).sum()),
        "bits_differ": nbits,
        "elements": a.numel(),
    }


TIERS = {"normal": None, "b23": 0, "b25": int(0.35 * (1 << 30))}  # free bytes reported to the patch
