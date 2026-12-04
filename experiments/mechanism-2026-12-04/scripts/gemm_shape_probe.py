"""Sensitivity of the logit GEMM bits to its shape (paper Table tab:mechanism), CUDA FP32 and autocast FP16.

The logit product of the assigner is coef (B, m, nm) @ proto (B, nm, npx), nm = 32, prototype grid 160 x 160
(npx = 25600, 640 px input). Operands are standard normal (seeded). Each probe computes the same logits twice with a
different GEMM shape and compares bits (integer view, common.diff); "sign flips" counts elements whose mask bit
(logit > 0) differs.

Top part (one input, B = 8, m = 80 unless stated):
  batch      : all 8 images in one batched product vs one image at a time, and vs two halves of 4;
  rows       : the first m rows computed with m rows vs with 80 rows, for every m in 1..79;
  zero_rows  : 13 zero rows appended vs not; row_perm : a random row permutation, compared after un-permuting;
  cols       : the first n columns computed with n columns vs with all npx, for n = npx - 1 and for every n in a
               sweep; and the column slice 5000:9001 computed alone vs taken from the full product.
Bottom part: for 300 random inputs (seeds 1..300, B = 8), the first m rows computed with m rows vs with 40 rows,
  for (FP16, m = 1), (FP32, m = 1), (FP32, m = 4), (FP32, m = 7): elements compared, elements differing, bits
  differing, sign flips.
usage: python gemm_shape_probe.py <out.json> [--inputs 300]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--inputs", type=int, default=300)
a = ap.parse_args()
dev = "cuda"
B, NM, MH, MW = 8, 32, 160, 160
NPX = MH * MW


def operands(seed, m):
    g = torch.Generator().manual_seed(seed)
    coef = torch.randn(B, m, NM, generator=g)
    proto = torch.randn(B, NM, NPX, generator=g)
    return coef.to(dev), proto.to(dev)


def mm(coef, proto, amp):
    with torch.autocast("cuda", enabled=amp):
        return coef @ proto


def cmp(x, y):
    d = common.diff(x.contiguous(), y.contiguous())
    d["sign_flips"] = int(((x > 0) != (y > 0)).sum())
    return d


top = {}
for amp in (True, False):
    key = "fp16_amp" if amp else "fp32"
    t = top[key] = {}
    coef, proto = operands(0, 80)
    full = mm(coef, proto, amp)
    one = torch.cat([mm(coef[i : i + 1], proto[i : i + 1], amp) for i in range(B)])
    halves = torch.cat([mm(coef[:4], proto[:4], amp), mm(coef[4:], proto[4:], amp)])
    t["batch_one_by_one"] = cmp(full, one)
    t["batch_halves"] = cmp(full, halves)
    t["rows_differ_m"] = [m for m in range(1, 80) if not cmp(full[:, :m], mm(coef[:, :m], proto, amp))["equal"]]
    z = torch.cat([coef, torch.zeros(B, 13, NM, device=dev)], 1)
    t["zero_rows_13"] = cmp(full, mm(z, proto, amp)[:, :80])
    perm = torch.randperm(80, generator=torch.Generator().manual_seed(1)).to(dev)
    inv = torch.argsort(perm)
    t["row_perm"] = cmp(full, mm(coef[:, perm], proto, amp)[:, inv])
    t["cols_npx_minus_1"] = cmp(full[..., : NPX - 1], mm(coef, proto[..., : NPX - 1], amp))
    t["cols_slice_5000_9001"] = cmp(full[..., 5000:9001], mm(coef, proto[..., 5000:9001].contiguous(), amp))
    sweep = [1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
             1023, 1024, 1025, 4095, 4096, 4097, 8192, 12800, 25599]
    t["cols_sweep_differ_n"] = [n for n in sweep if not cmp(full[..., :n], mm(coef, proto[..., :n], amp))["equal"]]
    t["cols_sweep"] = sweep
    print(key, json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in v if kk != "why"})
                           for k, v in t.items() if k != "cols_sweep"}), flush=True)

bottom = []
for amp, m in ((True, 1), (False, 1), (False, 4), (False, 7)):
    acc = {"elements": 0, "elements_differ": 0, "bits_differ": 0, "sign_flips": 0, "inputs_differ": 0}
    for seed in range(1, a.inputs + 1):
        coef, proto = operands(seed, 40)
        d = cmp(mm(coef, proto, amp)[:, :m], mm(coef[:, :m], proto, amp))
        for k in ("elements", "elements_differ", "bits_differ", "sign_flips"):
            acc[k] += d[k]
        acc["inputs_differ"] += not d["equal"]
    acc.update(dtype="fp16_amp" if amp else "fp32", m=m, vs_m=40, inputs=a.inputs)
    bottom.append(acc)
    print("bottom", json.dumps(acc), flush=True)

meta = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "matmul_precision": torch.get_float32_matmul_precision(), "B": B, "nm": NM, "grid": [MH, MW]}
json.dump({"meta": meta, "top": top, "bottom": bottom}, open(a.out, "w"), indent=1)
print("GEMM_DONE", flush=True)
