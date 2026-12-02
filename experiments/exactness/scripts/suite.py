"""Per-call bit-identity suite: original pair_overlaps vs the final patch (and the patch with int64 indices forced).

Cancellation-prone synthetic inputs (logits cancel to rounding noise) over 29 settings: dense and window routes, the
FP16 row-block path, rectangular, wide (m_w 2048 / 2100) and tall grids, boxes covering or exceeding the grid, NaN and
infinite boxes, zero selected pairs, more ground-truth slots than objects, batch 1 to 64, 640^2 grids. CUDA runs FP32 and
AMP at the normal tier and at forced tiers b=23 and b~25. FLAT=1 instead runs a case whose ground-truth flat index
exceeds 2^31. Writes one JSON record per run.
usage: python suite.py <cpu|cuda> <pair_overlaps_patch.py> <out.json> [seeds=3]
"""

from __future__ import annotations

import itertools
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
import common  # noqa: E402  (sets PAIR_OVERLAPS_PATCH=0 before the patch is loaded)

dev, patch_file, out = sys.argv[1], sys.argv[2], sys.argv[3]
seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
import ultralytics  # noqa: E402
from ultralytics.utils import tal as T  # noqa: E402

orig = T.SegTaskAlignedAssigner.pair_overlaps
N = common.load_module(patch_file, "pair_overlaps_patch")
assert T.SegTaskAlignedAssigner.pair_overlaps is orig

C = {  # name: (bs, na, counts, mh, mw, cancel, boolgt, kw)
    "dense_600+1x3_160": (4, 1600, [600, 1, 1, 1], 160, 160, True, True, {}),
    "dense_m50_160": (4, 800, [50, 50, 40, 1], 160, 160, True, True, {}),
    "dense_small_m": (4, 800, [5, 3, 2, 1], 160, 160, True, True, {}),
    "window_600+1x3_320": (4, 1600, [600, 1, 1, 1], 320, 320, True, True, {}),
    "dense_300+2x5_rect": (6, 1200, [300, 2, 2, 1, 1, 1], 100, 200, True, False, {}),
    "rowblock_rect_float": (3, 600, [250, 200, 3], 120, 90, True, False, {}),
    "mixed_random": (8, 900, [90, 5, 60, 1, 30, 7, 2, 1], 160, 224, True, True, {}),
    "plain_noncancel": (4, 1600, [200, 1, 3, 1], 160, 160, False, True, {}),
    "cover160": (3, 400, [100, 60, 1], 160, 160, True, True, {"special": "cover"}),
    "overcover320": (2, 400, [100, 5], 320, 320, True, True, {"special": "overcover"}),
    "cover320": (2, 700, [600, 3], 320, 320, True, True, {"special": "cover"}),
    "nan_inf160": (3, 600, [200, 100, 1], 160, 160, True, True, {"special": "nan"}),
    "nan_inf320": (2, 700, [600, 3], 320, 320, True, True, {"special": "nan"}),
    "zero_pairs": (3, 100, [0, 0, 0], 160, 160, True, True, {}),
    "extra_gt_slots": (3, 600, [200, 100, 4], 160, 160, True, True, {"extra": 7}),
    "extra_gt_slots_win": (3, 700, [600, 60, 4], 320, 320, True, True, {"extra": 7}),
    "wide_mw2100": (2, 400, [260, 100], 2, 2100, True, True, {}),
    "wide_mw2048": (2, 400, [260, 100], 2, 2048, True, True, {}),
    "tall_thin": (2, 400, [260, 100], 700, 3, True, True, {}),
    "bs1": (1, 800, [300], 160, 160, True, True, {}),
    "bs1_320": (1, 1000, [900], 320, 320, True, True, {"ng": 32}),
}
rng = random.Random(7)
for bs in (16, 33, 64):  # batch sizes with random per-image counts
    cs = [rng.choice([0, 1, 2, 5, 17, 40, 90]) for _ in range(bs)]
    C[f"batch{bs}_rand_160"] = (bs, 300, cs, 160, 160, True, True, {})
    C[f"batch{bs}_rand_320"] = (bs, 300, cs, 320, 320, True, False, {})
C["big_640"] = (4, 1500, [1200, 3, 2, 1], 640, 640, True, True, {"ng": 44})
C["big_cover640"] = (4, 1500, [1200, 3, 2, 1], 640, 640, True, True, {"ng": 44, "special": "cover"})
flat = bool(os.environ.get("FLAT"))
if flat:
    C = {"flat_gt_2g": (64, 400, [12] * 64, 320, 320, True, True, {"ng": 330})}
tiers = ["normal"] if (dev == "cpu" or flat) else list(common.TIERS)
amps = [False] if dev == "cpu" else [False, True]

records, t0 = [], time.time()
for (name, cfg), seed, amp, tier in itertools.product(C.items(), range(seeds), amps, tiers):
    bs, na, counts, mh, mw, cancel, boolgt, kw = cfg
    args, ng = common.gen(dev, bs, na, counts, mh, mw, cancel, boolgt, seed, **kw)
    free = common.TIERS[tier]
    ref = common.run(T.SegTaskAlignedAssigner, orig, args, ng, amp, free)
    cnt = {"bmm": 0, "isel": 0}
    _b, _i = torch.bmm, torch.Tensor.index_select
    torch.bmm = lambda *a, **k: (cnt.__setitem__("bmm", cnt["bmm"] + 1), _b(*a, **k))[1]
    torch.Tensor.index_select = lambda self, *a, **k: (cnt.__setitem__("isel", cnt["isel"] + 1), _i(self, *a, **k))[1]
    try:
        new = common.diff(ref, common.run(T.SegTaskAlignedAssigner, N.pair_overlaps, args, ng, amp, free))
    finally:
        torch.bmm, torch.Tensor.index_select = _b, _i
    route = ("rowblock" if cnt["bmm"] else "") + ("+window" if cnt["isel"] else "") or "plain-dense/none"
    N._I32_MAX = 1000  # forces int64 indices everywhere
    try:
        i64 = common.diff(ref, common.run(T.SegTaskAlignedAssigner, N.pair_overlaps, args, ng, amp, free))
    finally:
        N._I32_MAX = 2**31 - 1
    rec = {
        "setting": name,
        "seed": seed,
        "device": dev,
        "amp": amp,
        "tier": tier,
        "grid": [mh, mw],
        "bool_gt": boolgt,
        "route": route,
        "final": new,
        "final_int64": i64,
    }
    records.append(rec)
    if not (new["equal"] and i64["equal"]) or seed == 0:
        print(
            json.dumps({k: rec[k] for k in ("setting", "seed", "amp", "tier", "route")}),
            "equal",
            new["equal"],
            i64["equal"],
            flush=True,
        )
bad = sum(not (r["final"]["equal"] and r["final_int64"]["equal"]) for r in records)
routes = {}
for r in records:
    routes[r["route"]] = routes.get(r["route"], 0) + 1
meta = {
    "ultralytics": ultralytics.__version__,
    "torch": torch.__version__,
    "device": dev,
    "gpu": torch.cuda.get_device_name() if dev == "cuda" else None,
    "patch_sha256_16": common.sha16(patch_file),
    "runs": len(records),
    "mismatches": bad,
    "routes": routes,
    "seconds": round(time.time() - t0, 1),
}
json.dump({"meta": meta, "records": records}, open(out, "w"), indent=1)
print("SUMMARY", json.dumps(meta))
sys.exit(1 if bad else 0)
