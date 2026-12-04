"""Tables from the raw JSON. usage: python summarize.py <raw_dir> <out_dir>
Writes train_runs.csv, train_loss_equality.csv, small_calls.csv, small_summary.csv and tables.md."""

import csv
import json
import statistics
import sys
from pathlib import Path

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
ARMS = ("original", "fix27435", "final")
LABEL = {"original": "original", "fix27435": "#27435", "final": "final"}
md = []

# ---- Task A
runs = {}
for f in sorted(raw.glob("train_b*_r*.json")):
    d = json.load(open(f))
    b, arm, rep = d["args"]["batch"], d["arm"], int(f.stem.rsplit("_r", 1)[1])
    rows = d["rows"]
    runs[(b, arm, rep)] = dict(
        batch=b, arm=arm, rep=rep, reserved_it0=rows[0]["reserved"], reserved_it30=rows[30]["reserved"],
        reserved_last=rows[-1]["reserved"], sec_per_it=d["sec_per_it"], step_median=d["step_s_median"],
        peak_alloc_max=max(r["peak"] for r in rows), iters=len(rows), loss=[r["loss"] for r in rows],
        loss_items=[r["loss_items"] for r in rows], module=d["pair_overlaps_module"], tal=d["tal_sha"][:8])
cols = ["batch", "arm", "rep", "iters", "reserved_it0", "reserved_it30", "reserved_last", "peak_alloc_max",
        "sec_per_it", "step_median", "module", "tal", "loss_identical_to_original_rep1"]
eqrows = []
ref = {b: runs[(b, "original", 1)] for b in sorted({k[0] for k in runs})}
for k in sorted(runs):
    r = runs[k]
    r["loss_identical_to_original_rep1"] = r["loss"] == ref[k[0]]["loss"] and r["loss_items"] == ref[k[0]]["loss_items"]
    eqrows.append(dict(batch=k[0], arm=k[1], rep=k[2], identical=r["loss_identical_to_original_rep1"],
                       max_abs_diff=max(abs(x - y) for x, y in zip(r["loss"], ref[k[0]]["loss"])),
                       loss_first=r["loss"][0], loss_last=r["loss"][-1]))
with open(out / "train_runs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols, extrasaction="ignore")
    w.writeheader()
    for k in sorted(runs):
        w.writerow({c: (round(v, 4) if isinstance(v, float) else v) for c, v in runs[k].items()})
with open(out / "train_loss_equality.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(eqrows[0]))
    w.writeheader()
    w.writerows(eqrows)
md += ["## Task A: 100-iteration training (yolo26n-seg, 640 px, AMP)", "",
       "reserved GiB at it0 → it30 → last; s/it = mean over the 100 iterations (including batch generation); "
       "peak = max allocated GiB over the 100 iterations; loss = 100-step trajectory identical to original rep 1.", "",
       "| Batch | Rep | Arm | reserved GiB it0 → it30 → last | peak alloc GiB | s/it | step median s | loss = original |",
       "|---|---|---|---|---|---|---|---|"]
for b in sorted(ref):
    for rep in sorted({k[2] for k in runs}):
        for arm in ARMS:
            r = runs.get((b, arm, rep))
            if r:
                md.append(f"| {b} | {rep} | {LABEL[arm]} | {r['reserved_it0']:.2f} → {r['reserved_it30']:.2f} → "
                          f"{r['reserved_last']:.2f} | {r['peak_alloc_max']:.2f} | {r['sec_per_it']:.3f} | "
                          f"{r['step_median']:.3f} | {'yes' if r['loss_identical_to_original_rep1'] else 'NO'} |")
md += ["", "Minimum s/it over reps (and ratio to original):", "", "| Batch | original | #27435 | final | final / #27435 |",
       "|---|---|---|---|---|"]
for b in sorted(ref):
    m = {a: min(r["sec_per_it"] for k, r in runs.items() if k[0] == b and k[1] == a) for a in ARMS}
    md.append(f"| {b} | {m['original']:.3f} | {m['fix27435']:.3f} ({m['fix27435'] / m['original']:.2f}×) | "
              f"{m['final']:.3f} ({m['final'] / m['original']:.2f}×) | {m['final'] / m['fix27435']:.3f} |")
n_eq = sum(e["identical"] for e in eqrows)
md += ["", f"Loss trajectories identical to original rep 1 (total loss and the loss items, every step): "
       f"{n_eq} of {len(eqrows)} runs.", ""]

# ---- Task B
calls, summ = [], []
for f in sorted(raw.glob("small_*_replay.json")):
    tag = f.stem.replace("_replay", "")
    _, sz, b, amp = tag.split("_")
    for r in json.load(open(f)):
        row = dict(setting=tag, imgsz=int(sz), batch=int(b[1:]), amp=int(amp[3:]), file=r["file"], topk=r["topk"],
                   grid="x".join(map(str, r["grid"])), pairs=r["pairs"], route=r["route"],
                   equal_all=all(r["equal"].values()))
        for a, k in (("original", "original"), ("fix27435", "fix27435"), ("final", "patch")):
            row[f"{a}_min_ms"] = round(r["min_ms"][k], 4)
            row[f"{a}_median_ms"] = round(r["median_ms"][k], 4)
            row[f"{a}_peak_mib"] = round(r["peak_mib"][k], 2)
        calls.append(row)
with open(out / "small_calls.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(calls[0]))
    w.writeheader()
    w.writerows(calls)
md += ["## Task B: pair_overlaps per call on small problems", "",
       "Mean over 6 captured training calls (3 iterations × topk 10 and 7) of the per-call minimum over 30 interleaved "
       "rounds; peak = mean per-call max_memory_allocated increase. All timed outputs torch.equal (and bit-equal) to "
       "original.", "",
       "| imgsz | grid | batch | AMP | route (final) | pairs/call | original ms / MiB | #27435 ms / MiB | final ms / MiB "
       "| final / #27435 time (mean ms) | final / #27435 per call median (min–max) | final / original time "
       "| final / #27435 peak | equal |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
order = {"224": 0, "640": 1, "320": 2}
for tag in sorted({c["setting"] for c in calls}, key=lambda t: (order[t.split("_")[1]], -int(t[-1]))):
    cs = [c for c in calls if c["setting"] == tag]
    mean = lambda k: statistics.mean(c[k] for c in cs)
    s = dict(setting=tag, imgsz=cs[0]["imgsz"], grid=cs[0]["grid"], batch=cs[0]["batch"], amp=cs[0]["amp"],
             routes=";".join(sorted({c["route"] for c in cs})), pairs_mean=round(mean("pairs")), n_calls=len(cs),
             equal_all=all(c["equal_all"] for c in cs))
    for a in ARMS:
        s[f"{a}_ms"] = round(mean(f"{a}_min_ms"), 3)
        s[f"{a}_peak_mib"] = round(mean(f"{a}_peak_mib"), 1)
    s["final_over_fix_time"] = round(s["final_ms"] / s["fix27435_ms"], 3)
    pr = [c["final_min_ms"] / c["fix27435_min_ms"] for c in cs]
    s["final_over_fix_percall_median"] = round(statistics.median(pr), 3)
    s["final_over_fix_percall_min"], s["final_over_fix_percall_max"] = round(min(pr), 3), round(max(pr), 3)
    s["final_over_original_time"] = round(s["final_ms"] / s["original_ms"], 3)
    s["final_over_fix_peak"] = round(s["final_peak_mib"] / s["fix27435_peak_mib"], 3)
    s["final_over_original_peak"] = round(s["final_peak_mib"] / s["original_peak_mib"], 3)
    summ.append(s)
    md.append(f"| {s['imgsz']} | {s['grid']} | {s['batch']} | {'on' if s['amp'] else 'off'} | {s['routes']} | "
              f"{s['pairs_mean']} | {s['original_ms']:.2f} / {s['original_peak_mib']:.0f} | {s['fix27435_ms']:.2f} / "
              f"{s['fix27435_peak_mib']:.0f} | {s['final_ms']:.2f} / {s['final_peak_mib']:.0f} | "
              f"{s['final_over_fix_time']:.2f} | {s['final_over_fix_percall_median']:.2f} ({s['final_over_fix_percall_min']:.2f}–"
              f"{s['final_over_fix_percall_max']:.2f}) | {s['final_over_original_time']:.2f} | {s['final_over_fix_peak']:.2f} | "
              f"{'yes' if s['equal_all'] else 'NO'} |")
with open(out / "small_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(summ[0]))
    w.writeheader()
    w.writerows(summ)

# ---- Task C
cp = json.load(open(raw / "count_params.json"))
md += ["", "## Task C: element counts of yolo26n-seg.yaml", "",
       "| nc | parameters (model summary) | state_dict elements (parameters + BN buffers) | BN layers |",
       "|---|---|---|---|"]
for nc in ("1", "2", "80"):
    c = cp[nc]
    md.append(f"| {nc} | {c['parameters']:,} | {c['state_dict_elements']:,} | {c['bn_layers']} |")
(out / "tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
