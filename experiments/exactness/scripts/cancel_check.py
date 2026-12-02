"""The pitfall, reproducible: original vs final patch vs the intermediate revision r5 on cancellation-prone inputs.

r5 (historical/r5_tal.diff, applied to the installed tal.py at run time) let the free-memory tier shrink the logit GEMM
chunks (budget 2^b instead of 2^27), so at low tiers an image can form its own chunk with a smaller row count m. With
logits that cancel to rounding noise, the GEMM's row-count dependence then flips mask signs. The final patch keeps
upstream's chunks at every tier. CUDA: FP32 and AMP x tiers (normal, forced b=23, forced b~25) x seeds x 5 settings.
usage: python cancel_check.py <cpu|cuda> <pair_overlaps_patch.py> <r5_tal.diff> <out.json> [seeds=3]
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
import common  # noqa: E402

dev, patch_file, r5_diff, out = sys.argv[1:5]
seeds = int(sys.argv[5]) if len(sys.argv) > 5 else 3
import ultralytics  # noqa: E402
from ultralytics.utils import tal as T  # noqa: E402

orig = T.SegTaskAlignedAssigner.pair_overlaps
P = common.load_module(patch_file, "pair_overlaps_patch")
assert T.SegTaskAlignedAssigner.pair_overlaps is orig

# Rebuild r5's tal.py from the installed one and import it as a separate module (its own classes)
tmp = tempfile.mkdtemp()
r5_path = os.path.join(tmp, "tal_r5.py")
subprocess.run(["patch", "-s", "-o", r5_path, T.__file__, r5_diff], check=True)
R5 = common.load_module(r5_path, "ultralytics.utils.tal_r5")

CONFIGS = {  # name: (bs, na, counts, mh, mw, cancel, boolgt)
    "dense_600+1x3_160": (4, 1600, [600, 1, 1, 1], 160, 160, True, True),
    "window_600+1x3_320": (4, 1600, [600, 1, 1, 1], 320, 320, True, True),
    "dense_300+2x5_rect": (6, 1200, [300, 2, 2, 1, 1, 1], 100, 200, True, False),
    "mixed_random": (8, 900, [90, 5, 60, 1, 30, 7, 2, 1], 160, 224, True, True),
    "plain_noncancel": (4, 1600, [200, 1, 3, 1], 160, 160, False, True),
}
tiers = ["normal"] if dev == "cpu" else list(common.TIERS)
amps = [False] if dev == "cpu" else [False, True]
records, t0 = [], time.time()
for (name, cfg), seed, amp, tier in itertools.product(CONFIGS.items(), range(seeds), amps, tiers):
    args, ng = common.gen(dev, *cfg, seed)
    free = common.TIERS[tier]
    ref = common.run(T.SegTaskAlignedAssigner, orig, args, ng, amp, free)
    fin = common.diff(ref, common.run(T.SegTaskAlignedAssigner, P.pair_overlaps, args, ng, amp, free))
    r5 = common.diff(
        ref, common.run(R5.SegTaskAlignedAssigner, R5.SegTaskAlignedAssigner.pair_overlaps, args, ng, amp, free)
    )
    rec = {"setting": name, "seed": seed, "device": dev, "amp": amp, "tier": tier, "final": fin, "r5": r5}
    records.append(rec)
    if not fin["equal"] or not r5["equal"] or seed == 0:
        print(
            f"{dev} {name} seed{seed} amp={amp} tier={tier}: final_equal={fin['equal']} r5_equal={r5['equal']}"
            + ("" if r5["equal"] else f" (r5: {r5.get('elements_differ')} elements differ)"),
            flush=True,
        )
meta = {
    "ultralytics": ultralytics.__version__,
    "torch": torch.__version__,
    "device": dev,
    "gpu": torch.cuda.get_device_name() if dev == "cuda" else None,
    "patch_sha256_16": common.sha16(patch_file),
    "r5_tal_sha256_16": common.sha16(r5_path),
    "runs": len(records),
    "final_mismatch": sum(not r["final"]["equal"] for r in records),
    "r5_mismatch": sum(not r["r5"]["equal"] for r in records),
    "r5_mismatch_by_tier": {t: sum(not r["r5"]["equal"] for r in records if r["tier"] == t) for t in tiers},
    "seconds": round(time.time() - t0, 1),
}
json.dump({"meta": meta, "records": records}, open(out, "w"), indent=1)
print("SUMMARY", json.dumps(meta))
sys.exit(1 if meta["final_mismatch"] else 0)
