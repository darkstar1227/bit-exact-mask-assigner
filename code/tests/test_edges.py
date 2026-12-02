"""Bit-identity regression tests for pair_overlaps_patch against the installed upstream method (CPU, no GPU needed).

Run from the repository root:  python code/tests/test_edges.py [--device cuda]
Exit code 0 means every case returned the same dtype, shape and bytes as upstream.

Cases 1-6 are the counterexamples found in the 2026-12-02 review of the previous patch revision (sha256 66e8a0a8...).
Each now either takes an optimized route and matches, or falls back to the original method. The random cases force
each route (window, plain dense, row block) through the module's route threshold.
"""

from __future__ import annotations

import contextlib
import os
import sys

os.environ["PAIR_OVERLAPS_PATCH"] = "0"  # do not monkeypatch the class; call both versions directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402
from ultralytics.utils.tal import SegTaskAlignedAssigner  # noqa: E402

import pair_overlaps_patch as P  # noqa: E402

ORIG = SegTaskAlignedAssigner.pair_overlaps
FAILS = []
DEVICE = torch.device(sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu")


def to_dev(x):
    if isinstance(x, (tuple, list)):
        return type(x)(to_dev(v) for v in x)
    return x.to(DEVICE) if isinstance(x, torch.Tensor) else x


def same(x, y):
    return (
        x.dtype == y.dtype
        and x.shape == y.shape
        and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
    )


def check(name, obj, args, ctx=contextlib.nullcontext, expect_supported=None):
    if ctx is contextlib.nullcontext:  # the CPU-autocast case stays on the CPU
        args = to_dev(args)
    with ctx():
        ref = ORIG(obj, *args)
        try:
            got = P.pair_overlaps(obj, *args)
            ok = same(ref, got)
        except Exception as e:  # noqa: BLE001
            got, ok = repr(e)[:120], False
        sup = P._supported(args[7], args[2], args[6]) if not isinstance(ctx(), torch.autocast) else None
    if expect_supported is not None and sup is not None and sup != expect_supported:
        ok = False
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if sup is None else f"  (supported={sup})"))
    if not ok:
        FAILS.append(name)
        print(
            "     ref", ref.flatten()[:4].tolist(), "got", got if isinstance(got, str) else got.flatten()[:4].tolist()
        )


def assigner(bs=1, nmax=1, topk=10):
    obj = SegTaskAlignedAssigner(topk=topk, num_classes=1)
    obj.bs, obj.n_max_boxes = bs, nmax
    return obj


def review_cases():
    torch.manual_seed(0)
    # 1-3, 5: single-row boxes on a 1024x1152 grid (the review's construction)
    H, W, N = 1024, 1152, 30
    for kind in ("normal", "cpu-autocast", "bf16-box", "fp64-box"):
        tbox = {"bf16-box": torch.bfloat16, "fp64-box": torch.float64}.get(kind, torch.float32)
        x1, x2 = (258, 260) if kind == "bf16-box" else (0, 257)
        box = torch.tensor([x1, 0, x2, 1], dtype=tbox)
        gdt = torch.float64 if kind == "fp64-box" else torch.float32
        masks = torch.zeros((1, 1, H, W), dtype=torch.bool)
        if kind == "bf16-box":
            masks[0, 0, 0, 259] = True
        else:
            masks[0, 0, 0, x1:x2] = True
        ix = (torch.zeros(N, dtype=torch.long), torch.zeros(N, dtype=torch.long), torch.arange(N))
        args = (
            ix,
            box.reshape(1, 1, 4).to(gdt),
            box.repeat(1, N, 1),
            torch.ones((1, N, 1), dtype=gdt),
            torch.zeros((1, 1, 1), dtype=torch.long),
            torch.ones((1, N, 1)),
            torch.ones(1, 1, dtype=tbox),
            torch.ones((1, 1, H, W)),
            masks,
        )
        ctx = (
            (lambda: torch.autocast("cpu", dtype=torch.bfloat16)) if kind == "cpu-autocast" else contextlib.nullcontext
        )
        check(f"review: {kind}", assigner(), args, ctx, expect_supported={"bf16-box": False}.get(kind))
    # 4: row block with BF16 boxes on a tall 2100x512 grid, FP16 logits
    H, W = 2100, 512
    box = torch.tensor([0, 2048, 1, 2064], dtype=torch.bfloat16)
    masks = torch.zeros(1, 1, H, W, dtype=torch.bool)
    masks[0, 0, 2057, 0] = True
    ix = (torch.zeros(1, dtype=torch.long),) * 3
    args = (
        ix,
        box.float().view(1, 1, 4),
        box.view(1, 1, 4),
        torch.ones(1, 1, 1),
        torch.zeros(1, 1, 1, dtype=torch.long),
        torch.ones(1, 1, 1, dtype=torch.float16),
        torch.ones(1, 1, dtype=torch.bfloat16),
        torch.ones(1, 1, H, W, dtype=torch.float16),
        masks,
    )
    check("review: row block, bf16 box, tall grid", assigner(), args, expect_supported=False)
    # 6: plain dense on a 514x65281 grid (> 2**24 pixels): predicted area 33,554,431
    H, W = 514, 65281
    proto = torch.ones(1, 1, H, W)
    proto.view(-1)[:3] = 0.0
    masks = torch.zeros(1, 1, H, W, dtype=torch.bool)
    masks.view(-1)[3:6] = True
    args = (
        ix,
        torch.tensor([3, 0, 6, 1.0]).view(1, 1, 4),
        torch.tensor([0, 0, W, H], dtype=torch.float32).view(1, 1, 4),
        torch.ones(1, 1, 1),
        torch.zeros(1, 1, 1, dtype=torch.long),
        torch.ones(1, 1, 1),
        torch.ones(1, 1),
        proto,
        masks,
    )
    check("review: plain dense, grid > 2**24", assigner(), args, expect_supported=False)
    del proto, masks


def random_call(seed, bs, nmax, na, H, W, nc, box_dt, proto_dt, gt_dt):
    g = torch.Generator().manual_seed(seed)
    obj = assigner(bs, nmax, topk=4)
    # random candidate pairs (b, g, a), unique
    flat = torch.randperm(bs * nmax * na, generator=g)[: max(1, bs * nmax * na // 3)]
    b, rem = flat // (nmax * na), flat % (nmax * na)
    gi, a = rem // na, rem % na
    sc = torch.tensor([W, H, W, H], dtype=torch.float64)
    xy = torch.rand(bs, na, 2, generator=g, dtype=torch.float64) * sc[:2] * 1.1 - 0.05 * sc[:2]
    wh = torch.rand(bs, na, 2, generator=g, dtype=torch.float64) * sc[:2] * 0.6
    pd = torch.cat([xy, xy + wh], -1).to(box_dt)  # boxes in grid units; mask_scale = 1
    gxy = torch.rand(bs, nmax, 2, generator=g, dtype=torch.float64) * sc[:2] * 0.8
    gt = torch.cat([gxy, gxy + sc[:2] * 0.2], -1).to(
        box_dt if box_dt in (torch.float32, torch.float64) else torch.float32
    )
    scores = torch.rand(bs, na, 1, generator=g).to(gt.dtype)
    labels = torch.zeros(bs, nmax, 1, dtype=torch.long)
    coef = torch.randn(bs, na, nc, generator=g).to(proto_dt)
    proto = torch.randn(bs, nc, H, W, generator=g).to(proto_dt)
    masks = (torch.rand(bs, nmax, H, W, generator=g) > 0.6).to(gt_dt)
    mscale = torch.ones(bs, 4, dtype=box_dt)
    return obj, ((b, gi, a), gt, pd, scores, labels, coef, mscale, proto, masks)


def random_cases():
    combos = [  # (box dtype, proto dtype, gt dtype, H, W)
        (torch.float32, torch.float32, torch.bool, 48, 64),
        (torch.float32, torch.float32, torch.uint8, 33, 47),
        (torch.float64, torch.float32, torch.float32, 40, 40),
        (torch.float16, torch.float32, torch.bool, 64, 48),
        (torch.bfloat16, torch.float32, torch.bool, 64, 64),
        (torch.float32, torch.float16, torch.bool, 256, 256),  # FP16 logits: row block when dense is forced
        (torch.bfloat16, torch.float32, torch.bool, 256, 64),  # BF16 at the largest supported grid side
        (torch.float16, torch.float32, torch.bool, 6, 2048),  # FP16 at the largest supported grid side
        (torch.bfloat16, torch.float32, torch.bool, 300, 64),  # BF16 grid side > 256: must fall back
    ]
    saved = P._DENSE_PX
    try:
        for route, thr in (("window", -(1 << 62)), ("dense", 1 << 62)):
            P._DENSE_PX = thr
            for k, (bdt, pdt, gdt, H, W) in enumerate(combos):
                for seed in range(3):
                    obj, args = random_call(
                        100 * k + seed, bs=3, nmax=4, na=60, H=H, W=W, nc=8, box_dt=bdt, proto_dt=pdt, gt_dt=gdt
                    )
                    name = f"random {route}: box {str(bdt)[6:]}, proto {str(pdt)[6:]}, gt {str(gdt)[6:]}, {H}x{W}, seed {seed}"
                    check(name, obj, args)
        # BF16 boxes scaled by a BF16 mask_scale of 0.3: the scaled boxes round in BF16 before cropping
        for route, thr in (("window", -(1 << 62)), ("dense", 1 << 62)):
            P._DENSE_PX = thr
            for seed in range(3):
                obj, args = random_call(900 + seed, 3, 4, 60, 64, 64, 8, torch.bfloat16, torch.float32, torch.bool)
                args = list(args)
                args[2] = (args[2].float() / 0.3 + 0.37).to(torch.bfloat16)  # boxes at 1/0.3 scale, off-grid
                args[6] = torch.full((3, 4), 0.3, dtype=torch.bfloat16)
                check(f"random {route}: bf16 box, bf16 mask_scale 0.3, seed {seed}", obj, tuple(args))
        # default floating dtype changed to FP64 (the window buffers must not follow it)
        P._DENSE_PX = -(1 << 62)
        torch.set_default_dtype(torch.float64)
        obj, args = random_call(7, 2, 3, 40, 40, 56, 8, torch.float32, torch.float32, torch.bool)
        check("random window: default dtype float64", obj, args)
    finally:
        torch.set_default_dtype(torch.float32)
        P._DENSE_PX = saved


if __name__ == "__main__":
    torch.set_num_threads(4)
    review_cases()
    random_cases()
    print(f"device {DEVICE}, torch {torch.__version__}")
    print(f"\n{'FAILED: ' + str(len(FAILS)) if FAILS else 'all passed'}")
    sys.exit(1 if FAILS else 0)
