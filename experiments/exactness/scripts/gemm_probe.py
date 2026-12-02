"""Row-count dependence of the logit GEMM: logits of the first m rows computed with m rows vs with 600 rows.

Same operands (cancellation-prone: logits cancel to rounding noise), only the number of rows in the product changes.
Reports differing logit elements, differing bits and mask sign flips for FP32 and (CUDA) autocast FP16.
usage: python gemm_probe.py <cpu|cuda> <out.json>
"""

from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import common  # noqa: E402

dev, out = sys.argv[1], sys.argv[2]
g = torch.Generator().manual_seed(0)
nm, mh, mw = 32, 160, 160
proto = torch.randn(1, nm, mh, mw, generator=g)
proto[:, nm // 2 :] = -proto[:, : nm // 2]
coef = torch.randn(600, nm, generator=g)
coef[:, nm // 2 :] = coef[:, : nm // 2]
proto, coef = proto.to(dev), coef.to(dev)
rows = []
for amp in [False] if dev == "cpu" else [False, True]:
    with torch.autocast("cuda", enabled=amp):
        full = coef[None] @ proto.flatten(2)  # m = 600
        for m in (1, 2, 7, 16, 17, 80):
            part = coef[None, :m] @ proto.flatten(2)
            d = common.diff(full[:, :m].contiguous(), part)
            d.update(m=m, amp=amp, dtype=str(part.dtype), sign_flips=int(((part > 0) != (full[:, :m] > 0)).sum()))
            rows.append(d)
            print(json.dumps(d), flush=True)
meta = {"torch": torch.__version__, "device": dev, "gpu": torch.cuda.get_device_name() if dev == "cuda" else None}
json.dump({"meta": meta, "rows": rows}, open(out, "w"), indent=1)
