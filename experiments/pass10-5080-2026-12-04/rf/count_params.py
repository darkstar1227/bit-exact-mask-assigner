"""Task C: element counts of yolo26n-seg.yaml for nc=1 and nc=2 (CPU only).

Counts trainable parameters (what the Ultralytics model summary prints) and all state_dict elements (parameters plus
BatchNorm buffers), which is what the earlier e2e_compare.py summed as "differing=<n>/<total>".
usage (via run.sh base): python count_params.py <out.json>
"""

import json
import sys

from ultralytics.nn.tasks import SegmentationModel

res = {}
for nc in (1, 2, 80):
    m = SegmentationModel("yolo26n-seg.yaml", nc=nc, verbose=False)
    sd = m.float().state_dict()
    bufs = dict(m.named_buffers())
    res[nc] = dict(
        parameters=sum(p.numel() for p in m.parameters()),
        state_dict_elements=sum(v.numel() for v in sd.values()),
        buffer_elements=sum(v.numel() for v in bufs.values()),
        bn_layers=sum(k.endswith("num_batches_tracked") for k in sd),
        nc_dependent={k: list(v.shape) for k, v in sd.items() if nc in v.shape and nc > 2},
    )
    print(nc, {k: v for k, v in res[nc].items() if k != "nc_dependent"})
d1, d2 = res[1]["state_dict_elements"], res[2]["state_dict_elements"]
print("state_dict nc=2 minus nc=1:", d2 - d1)
json.dump(res, open(sys.argv[1], "w"), indent=1)
