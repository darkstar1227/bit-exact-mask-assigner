"""Per-call bit-identity on real COCO training batches, and input dumps for replay timing.

Trains one epoch with the original 8.4.220 method (its output drives training). On every call of
SegTaskAlignedAssigner.pair_overlaps (training one2many/one2one and in-training validation loss) the #27435 method and
the patch run on the same inputs in the same autocast state; dtype, shape and all bits are compared. A few training
calls are saved for replay.py. usage (via run.sh base): python percall.py --model M.pt --data percall.yaml --imgsz 640
--batch 8 --amp 1 --fix_tal tree_fix/.../tal.py --patch pair_overlaps_patch.py --out DIR [--dump_n 6]"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

import common

ap = argparse.ArgumentParser()
for k, d in (("model", None), ("data", None), ("fix_tal", None), ("patch", None), ("out", None)):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--amp", type=int, default=1)
ap.add_argument("--dump_n", type=int, default=6)
ap.add_argument("--n_train", type=int, default=256)
a = ap.parse_args()
out = Path(a.out)
(out / "dumps").mkdir(parents=True, exist_ok=True)

from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import tal  # noqa: E402

FIX, PN = common.load_fix(a.fix_tal), common.load_patch(a.patch)
ORIG = tal.SegTaskAlignedAssigner.pair_overlaps
assert ORIG.__module__ == "ultralytics.utils.tal"
nb = math.ceil(a.n_train / a.batch)
stride = max(1, (2 * nb) // a.dump_n) | 1  # odd, so one2many and one2one calls are both sampled
st = {"phase": "val", "i": 0, "i_train": 0, "dumped": 0}
recs = []


def hook(self, indices, gt_bboxes, pd_bboxes, scores, labels, pd_coef, mask_scale, proto, gt_masks):
    args = (indices, gt_bboxes, pd_bboxes, scores, labels, pd_coef, mask_scale, proto, gt_masks)  # upstream passes kwargs
    out_o = ORIG(self, *args)
    ac = torch.is_autocast_enabled("cuda")
    out_f = FIX.SegTaskAlignedAssigner.pair_overlaps(common.as_cls(self, FIX.SegTaskAlignedAssigner), *args)
    out_p, route, cnt = common.probe_route(PN, lambda: PN.pair_overlaps(self, *args))
    (b, g, an), gt_masks, proto = args[0], args[-1], args[-2]
    r = dict(i=st["i"], phase=st["phase"], topk=self.topk, bs=self.bs, n_max_boxes=self.n_max_boxes,
             gt_slots=gt_masks.shape[1], anchors=args[2].shape[1], grid=list(proto.shape[-2:]), pairs=int(b.numel()),
             autocast=ac, out_dtype=str(out_o.dtype), nan=int(out_o.isnan().sum()),
             eq_fix=common.same_bits(out_f, out_o), eq_patch=common.same_bits(out_p, out_o), route=route,
             supported=bool(PN._supported(proto, args[2], args[6])), **cnt)  # False = patch fell back to upstream
    if st["phase"] == "train":
        if st["i_train"] % stride == 0 and st["dumped"] < a.dump_n:
            binary = bool(((gt_masks == 0) | (gt_masks == 1)).all())
            assert binary
            cpu = lambda x: tuple(cpu(y) for y in x) if isinstance(x, tuple) else x.detach().cpu()
            sv = list(cpu(args))
            sv[-1] = sv[-1].bool()  # binary masks: stored as bool, restored to gt_dtype on load
            torch.save(dict(state={k: getattr(self, k) for k in ("bs", "n_max_boxes", "topk", "topk2", "alpha", "beta",
                                                                  "eps", "num_classes", "stride")},
                            autocast=ac, gt_dtype=str(gt_masks.dtype), args=sv, rec=r),
                       out / "dumps" / f"call{st['i']:04d}.pt")
            r["dumped"] = True
            st["dumped"] += 1
        st["i_train"] += 1
    recs.append(r)
    st["i"] += 1
    return out_o


tal.SegTaskAlignedAssigner.pair_overlaps = hook
model = YOLO(a.model)
model.add_callback("on_train_batch_start", lambda tr: st.update(phase="train"))
model.add_callback("on_train_batch_end", lambda tr: st.update(phase="val"))
smi0, t0 = common.smi(), time.time()
model.train(data=a.data, epochs=1, imgsz=a.imgsz, batch=a.batch, amp=bool(a.amp), workers=0, seed=0, deterministic=True,
            close_mosaic=0, plots=False, val=True, device=0, project=str(out), name="run", exist_ok=True, verbose=False)
summ = dict(model=Path(a.model).name, imgsz=a.imgsz, batch=a.batch, amp=a.amp, calls=len(recs),
            train_calls=sum(r["phase"] == "train" for r in recs), val_calls=sum(r["phase"] == "val" for r in recs),
            autocast_calls=sum(r["autocast"] for r in recs), mismatch_fix=sum(not r["eq_fix"] for r in recs),
            mismatch_patch=sum(not r["eq_patch"] for r in recs), fallback_calls=sum(not r["supported"] for r in recs),
            nan_calls=sum(r["nan"] > 0 for r in recs),
            routes={k: sum(r["route"] == k for r in recs) for k in sorted({r["route"] for r in recs})},
            pairs_max=max(r["pairs"] for r in recs), gt_slots_max=max(r["gt_slots"] for r in recs),
            dumped=st["dumped"], seconds=round(time.time() - t0, 1), smi_before=smi0, smi_after=common.smi())
json.dump(dict(summary=summ, calls=recs), open(out / "percall.json", "w"), indent=1)
print("PERCALL", json.dumps(summ))
