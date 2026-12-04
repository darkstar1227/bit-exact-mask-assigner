"""Summary statistics of the SN7 YOLO-seg variants written by sn7_convert.py (prints only summaries).

usage: python sn7_stats.py OUT_DIR [--batches 1,2,4,8]
For each variant (full -> imgsz 1024, tiles512 -> imgsz 512) and split: images, instances, instances per image
(mean, median, p95, max), mask area in input px^2 (COCO small < 32^2, medium 32^2..96^2, large >= 96^2, median), and a
rough peak-memory estimate of one training step from the label counts (formulas below; they are NOT calibrated, the
dry run on a measured GPU is the check).
Memory model (fp32 bytes; AMP halves the mask part):
  A = 8400 * (imgsz/640)^2 anchors, P = (imgsz/4)^2 prototype grid.
  G = ground-truth boxes per training sample after mosaic: typical = 1.5 * mean count, worst = 4 * p95 count (a mosaic
      at scale 0.5 shows the whole 2x2 canvas = four images); n_max_boxes of a batch is the largest G in it.
  assigner  ~ batch * G * A * 4 B * 8   (about eight (batch, G, A) tensors alive at once)
  mask loss ~ batch * n_fg * P * 4 B * 4 (n_fg = min(A, 2 * G) anchors per sample; four (n_fg, P) tensors kept
                                          for backward per sample)
"""

import argparse
import statistics as st
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--batches", default="1,2,4,8")
a = ap.parse_args()
out = Path(a.out)
GIB = 2**30


def poly_area(v):
    x, y = v[0::2], v[1::2]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def pct(v, q):
    return float(np.percentile(v, q))


for var, imgsz in (("full", 1024), ("tiles512", 512)):
    if not (out / var / "labels").is_dir():
        continue
    A = 8400 * (imgsz / 640) ** 2
    P = (imgsz / 4) ** 2
    print(f"\n## {var} (imgsz {imgsz}; anchors {A:.0f}; prototype grid {P:.0f})")
    print("| split | images | empty images | instances | per image mean | median | p95 | max | >2000 | small % | medium % | large % | median area px2 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    stats = {}
    for split in ("train", "val"):
        counts, areas = [], []
        for f in sorted((out / var / "labels" / split).glob("*.txt")):
            rows = [np.array(l.split()[1:], dtype=np.float64) for l in f.read_text().splitlines() if l.strip()]
            counts.append(len(rows))
            areas += [poly_area(r) * imgsz * imgsz for r in rows]
        ar = np.array(areas) if areas else np.zeros(1)
        n = len(counts)
        stats[split] = (counts, ar)
        sm, md = (ar < 32**2).mean() * 100, ((ar >= 32**2) & (ar < 96**2)).mean() * 100
        print(f"| {split} | {n} | {sum(c == 0 for c in counts)} | {sum(counts)} | {st.mean(counts):.1f} | "
              f"{st.median(counts):.0f} | {pct(counts, 95):.0f} | {max(counts)} | {sum(c > 2000 for c in counts)} | "
              f"{sm:.1f} | {md:.1f} | {max(0.0, 100 - sm - md):.1f} | {np.median(ar):.0f} |")
    counts = stats["train"][0]
    g_typ, g_worst = 1.5 * st.mean(counts), 4 * pct(counts, 95)
    print(f"\nPeak memory estimate (train split counts), GiB; assigner / mask loss / total:")
    print("| batch | G typical | G worst | typical (fp32) | worst (fp32) | worst (amp, mask part halved) |")
    print("|---|---|---|---|---|---|")
    for b in (int(x) for x in a.batches.split(",")):
        def est(g, amp=False):
            asg = b * g * A * 4 * 8
            mk = b * min(A, 2 * g) * P * 4 * 4 * (0.5 if amp else 1)
            return asg, mk
        t, w, wa = est(g_typ), est(g_worst), est(g_worst, True)
        f = lambda x: f"{x[0] / GIB:.1f} + {x[1] / GIB:.1f} = {(x[0] + x[1]) / GIB:.1f}"
        print(f"| {b} | {g_typ:.0f} | {g_worst:.0f} | {f(t)} | {f(w)} | {f(wa)} |")
sys.exit(0)
