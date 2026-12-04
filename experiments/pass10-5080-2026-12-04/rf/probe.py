"""Synthetic training probe (no real data), adapted from an earlier probe of the previous revision (100 iter, 640, AMP).

run:     plain training for --iters steps with whatever pair_overlaps the arm provides; records reserved memory,
         peak allocated memory, step time and the loss of every step.
         arm original -> tree_base; arm fix27435 -> tree_fix; arm final -> tree_base + import of the patch file.
capture: training driven by the original method; saves the inputs of a few real pair_overlaps calls for replay.py.

Model: yolo26n-seg.yaml with nc=1, weights loaded from the official yolo26n-seg.pt (YOLO_PT). SGD lr 1e-4,
momentum 0.9, GradScaler. Each image has 5-60 random ellipses with sides 10-120 px; images are uniform noise.
usage (via run.sh): python probe.py --arm original|fix27435|final --out F.json [--mode run|capture] [--iters 100]
[--batch 8] [--imgsz 640] [--amp 1] [--patch pair_overlaps_patch.py] [--dump_dir D --dump_from 2 --dump_n 6]
"""

import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--mode", default="run")
p.add_argument("--arm", required=True)
p.add_argument("--iters", type=int, default=100)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--amp", type=int, default=1)
p.add_argument("--patch", default="pair_overlaps_patch.py")
p.add_argument("--dump_dir", default="")
p.add_argument("--dump_from", type=int, default=2)  # first iteration whose calls are saved (capture mode)
p.add_argument("--dump_n", type=int, default=6)
p.add_argument("--out", required=True)
a = p.parse_args()
dev = torch.device("cuda:0")
GiB, MiB = 2**30, 2**20

if a.arm == "final":
    sys.path.insert(0, os.path.dirname(os.path.abspath(a.patch)))
    import pair_overlaps_patch  # noqa: F401  (enables itself on import)

import ultralytics  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.nn.tasks import SegmentationModel  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402
from ultralytics.utils import tal as T  # noqa: E402

TAL_SHA = hashlib.sha256(open(T.__file__, "rb").read()).hexdigest()
PO_MOD = T.SegTaskAlignedAssigner.pair_overlaps.__module__
EXPECT = {"original": ("ultralytics.utils.tal", "f4a1d6ef"), "fix27435": ("ultralytics.utils.tal", "24b72bb4"),
          "final": ("pair_overlaps_patch", "f4a1d6ef")}[a.arm]
assert (PO_MOD, TAL_SHA[:8]) == EXPECT, (a.arm, PO_MOD, TAL_SHA[:8])
assert a.mode == "run" or a.arm == "original"
print("ultralytics", ultralytics.__version__, "tal.py sha256", TAL_SHA[:16], "pair_overlaps from", PO_MOD, flush=True)

torch.manual_seed(0)
torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
rng = np.random.default_rng(0)
MR = 4
H = W = a.imgsz
MH, MW = H // MR, W // MR
model = SegmentationModel("yolo26n-seg.yaml", nc=1, verbose=False)
pt = os.environ["YOLO_PT"]
ck = torch.load(pt, map_location="cpu", weights_only=False)
model.load(ck["model"] if isinstance(ck, dict) else ck, verbose=False)
PT_SHA = hashlib.sha256(open(pt, "rb").read()).hexdigest()
print("loaded weights sha256", PT_SHA[:16], flush=True)
model.args = get_cfg(DEFAULT_CFG, dict(batch=a.batch, imgsz=a.imgsz, mask_ratio=MR, overlap_mask=True))
model = model.to(dev).train()
for prm in model.parameters():
    prm.requires_grad_(True)
model.criterion = model.init_criterion()


def make_batch(bs):
    masks = torch.zeros(bs, MH, MW)
    yy, xx = np.mgrid[0:MH, 0:MW]
    bi, boxes = [], []
    for i in range(bs):
        for j in range(int(rng.integers(5, 61))):
            w, h = rng.uniform(10, 120) / W, rng.uniform(10, 120) / H
            cx, cy = rng.uniform(w / 2, 1 - w / 2), rng.uniform(h / 2, 1 - h / 2)
            ell = ((xx + 0.5) / MW - cx) ** 2 / (w / 2) ** 2 + ((yy + 0.5) / MH - cy) ** 2 / (h / 2) ** 2 <= 1
            masks[i][torch.from_numpy(ell)] = j + 1
            bi.append(i)
            boxes.append([cx, cy, w, h])
    return dict(masks=masks, sem_masks=torch.zeros(bs, MH, MW), batch_idx=torch.tensor(bi, dtype=torch.float32),
                cls=torch.zeros(len(bi), 1), bboxes=torch.tensor(boxes, dtype=torch.float32))


st = {"it": 0, "dumped": 0}
if a.mode == "capture":
    os.makedirs(a.dump_dir, exist_ok=True)
    ORIG = T.SegTaskAlignedAssigner.pair_overlaps

    def hook(self, indices, gt_bboxes, pd_bboxes, scores, labels, pd_coef, mask_scale, proto, gt_masks):
        args = (indices, gt_bboxes, pd_bboxes, scores, labels, pd_coef, mask_scale, proto, gt_masks)
        out = ORIG(self, *args)
        if st["it"] >= a.dump_from and st["dumped"] < a.dump_n:
            assert bool(((gt_masks == 0) | (gt_masks == 1)).all())
            cpu = lambda x: tuple(cpu(y) for y in x) if isinstance(x, tuple) else x.detach().cpu()
            sv = list(cpu(args))
            sv[-1] = sv[-1].bool()
            rec = dict(it=st["it"], phase="train", topk=self.topk, bs=self.bs, n_max_boxes=self.n_max_boxes,
                       gt_slots=gt_masks.shape[1], grid=list(proto.shape[-2:]), pairs=int(indices[0].numel()))
            torch.save(dict(state={k: getattr(self, k) for k in ("bs", "n_max_boxes", "topk", "topk2", "alpha", "beta",
                                                                  "eps", "num_classes", "stride")},
                            autocast=torch.is_autocast_enabled("cuda"), gt_dtype=str(gt_masks.dtype), args=sv, rec=rec),
                       os.path.join(a.dump_dir, f"call{st['dumped']:04d}.pt"))
            st["dumped"] += 1
        return out

    T.SegTaskAlignedAssigner.pair_overlaps = hook

scaler = torch.amp.GradScaler("cuda", enabled=bool(a.amp))
opt = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9)
ctx = (lambda: torch.autocast("cuda")) if a.amp else nullcontext
rows, tstep = [], []
t0 = time.time()
for it in range(a.iters):
    st["it"] = it
    b = {k: v.to(dev) for k, v in make_batch(a.batch).items()}
    b["img"] = torch.rand(a.batch, 3, H, W, device=dev)
    torch.cuda.synchronize()
    ts = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with ctx():
        loss, _ = model.loss(b)
    scaler.scale(loss.sum()).backward()
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    tstep.append(time.perf_counter() - ts)
    rows.append(dict(it=it, reserved=torch.cuda.memory_reserved() / GiB, peak=torch.cuda.max_memory_allocated() / GiB,
                     loss=float(loss.sum()), loss_items=[float(x) for x in loss.detach().float().reshape(-1)]))
    if a.mode == "capture" and st["dumped"] >= a.dump_n:
        break
dt = (time.time() - t0) / len(rows)
res = dict(mode=a.mode, arm=a.arm, args=vars(a), tal_sha=TAL_SHA, pair_overlaps_module=PO_MOD, weights_sha=PT_SHA,
           sec_per_it=dt, step_s_mean=float(np.mean(tstep)), step_s_median=float(np.median(tstep)), rows=rows,
           dumped=st["dumped"], torch=torch.__version__, ultralytics=ultralytics.__version__)
json.dump(res, open(a.out, "w"), indent=1)
r = rows
print(f"RUN {a.arm} b{a.batch} {H} amp{a.amp} s/it={dt:.3f} step_median={np.median(tstep):.3f} "
      f"reserved it0={r[0]['reserved']:.2f} it30={r[min(30, len(r) - 1)]['reserved']:.2f} last={r[-1]['reserved']:.2f} "
      f"peak max={max(x['peak'] for x in r):.2f} loss_last={r[-1]['loss']:.6f} dumped={st['dumped']}", flush=True)
