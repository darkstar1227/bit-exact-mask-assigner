"""Build CSV + markdown tables from the collected raw results. usage: python summarize.py <raw_dir> <results_dir>
raw_dir holds pc/<cfg>/{percall.json,replay.json}, speed/<run>/final.json, e2e/<run>/{final.json,results.csv}."""

import csv
import json
import statistics
import sys
from pathlib import Path

raw, outd = Path(sys.argv[1]), Path(sys.argv[2])
outd.mkdir(parents=True, exist_ok=True)
ARMS = ("original", "fix27435", "patch")
md = []


def write(name, rows, title, cols=None):
    cols = cols or list(rows[0])
    with open(outd / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    md.append(f"## {title}\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
    md.extend("| " + " | ".join(str(r[c]) for c in cols) + " |\n" for r in rows)
    md.append("\n")


def cfg_of(d):
    p = d.name.split("_")  # pc_<m>_<imgsz>_b<batch>_amp<a>
    return dict(model=f"yolo26{p[1]}-seg", imgsz=int(p[2]), batch=int(p[3][1:]), amp=int(p[4][3:]))


pcs = sorted((raw / "pc").glob("pc_*"), key=lambda d: ("nsm".index(d.name.split("_")[1]), int(d.name.split("_")[2]),
                                                       int(d.name.split("_")[3][1:]), -int(d.name[-1])))
eq_rows, t_rows, call_rows = [], [], []
for d in pcs:
    c = cfg_of(d)
    s = json.load(open(d / "percall.json"))["summary"]
    eq_rows.append(dict(**c, calls=s["calls"], train_calls=s["train_calls"], val_calls=s["val_calls"],
                        autocast_calls=s["autocast_calls"], mismatch_27435=s["mismatch_fix"],
                        mismatch_patch=s["mismatch_patch"], fallback_calls=s.get("fallback_calls", ""), nan_calls=s["nan_calls"],
                        routes="; ".join(f"{k} {v}" for k, v in s["routes"].items()), max_pairs=s["pairs_max"],
                        max_gt_slots=s["gt_slots_max"]))
    rp = json.load(open(d / "replay.json"))
    for r in rp:
        call_rows.append(dict(**c, call=r["file"][4:8], topk=r["topk"], pairs=r["pairs"], gt_slots=r["gt_slots"],
                              route=r["route"], **{f"min_ms_{a}": round(r["min_ms"][a], 2) for a in ARMS},
                              **{f"median_ms_{a}": round(r["median_ms"][a], 2) for a in ARMS},
                              **{f"peak_mib_{a}": round(r["peak_mib"][a], 1) for a in ARMS},
                              equal_all=all(r["equal"].values())))
    mean = lambda k, a: statistics.mean(r[k][a] for r in rp)
    t_rows.append(dict(**c, dumped_calls=len(rp), routes="; ".join(sorted({r["route"] for r in rp})),
                       **{f"ms_{a}": round(mean("min_ms", a), 2) for a in ARMS},
                       **{f"peak_mib_{a}": round(mean("peak_mib", a), 1) for a in ARMS},
                       speedup_vs_original=round(mean("min_ms", "original") / mean("min_ms", "patch"), 2),
                       speedup_vs_27435=round(mean("min_ms", "fix27435") / mean("min_ms", "patch"), 2),
                       replay_bit_identical=all(all(r["equal"].values()) for r in rp)))
if eq_rows:
    write("percall_equality", eq_rows, "Per-call bit identity on every call of a 1-epoch training run (vs original)")
    write("percall_timing", t_rows, "Per-call time and peak memory on replayed real calls (mean over dumped calls of "
          "the per-call minimum over 20 interleaved rounds; peak = allocation increase during the call)")
    write("percall_timing_calls", call_rows, "Per dumped call")

sp = {}
for f in sorted((raw / "speed").glob("*/final.json")):
    r = json.load(open(f))
    _, m, b, arm, rep = f.parent.name.split("_")
    sp.setdefault((m, int(b[1:])), {}).setdefault(arm, []).append(r)
s_rows = []
for (m, b), arms in sp.items():
    for arm in ("base", "fix", "patch"):
        rs = arms.get(arm, [])
        if not rs:
            continue
        s_rows.append(dict(model=f"yolo26{m}-seg", imgsz=640, batch=b,
                           arm={"base": "original", "fix": "#27435", "patch": "patch"}[arm], repeats=len(rs),
                           s_per_it_min_of_medians=round(min(r["s_per_it_median"] for r in rs), 4),
                           s_per_it_medians="; ".join(f"{r['s_per_it_median']:.4f}" for r in rs),
                           reserved_first_mib=round(min(r["reserved_first_mib"] for r in rs)),
                           reserved_last_mib=round(min(r["reserved_last_mib"] for r in rs)),
                           reserved_max_mib=round(min(r["reserved_max_mib"] for r in rs)),
                           max_alloc_mib=round(min(r["max_alloc_last_mib"] for r in rs))))
if s_rows:
    write("speed_runs", s_rows, "Training speed and reserved memory (1 epoch, 256 images, 32 or 16 iterations; arms "
          "rotated over 3 repeats; min over repeats of the per-run median s/it; memory = min over repeats)")


def rcsv(p):
    rows = list(csv.DictReader(open(p)))
    return {k.strip(): [float(r[k]) for r in rows] for k in rows[0]}


e_rows = []
runs = {f.parent.name: f.parent for f in (raw / "e2e").glob("*/final.json")}
for name in sorted(runs, key=lambda n: (n[-1] == "0", ["base", "baserep", "fix", "patch"].index(n.split("_")[0]))):
    d = runs[name]
    r = json.load(open(d / "final.json"))
    ref = runs.get("base_" + name.split("_")[1])
    ca, cb = rcsv(d / "results.csv"), rcsv(ref / "results.csv")
    csv_diff = max(max(abs(x - y) for x, y in zip(ca[k], cb[k])) for k in ca if k != "time")
    rb = json.load(open(ref / "final.json"))
    hl, hb = r["hashes"]["last.pt"]["model_state_dict"], r["hashes"]["best.pt"]["model_state_dict"]
    fv = r["final_val"]
    e_rows.append(dict(run=name, arm={"base": "original", "baserep": "original (rerun)", "fix": "#27435",
                                      "patch": "patch"}[name.split("_")[0]], overlap_mask=r["overlap"],
                       results_csv_max_abs_diff_vs_base=csv_diff, final_val_equal=fv == rb["final_val"],
                       box_map50=round(fv["box_map50"], 6), box_map50_95=round(fv["box_map"], 6),
                       mask_map50=round(fv["mask_map50"], 6), mask_map50_95=round(fv["mask_map"], 6),
                       last_pt_tensor_sha256=hl[0][:16], best_pt_tensor_sha256=hb[0][:16],
                       weights_equal_base=(hl == rb["hashes"]["last.pt"]["model_state_dict"]
                                           and hb == rb["hashes"]["best.pt"]["model_state_dict"]),
                       n_params=hl[1], s_per_it_median=round(r["s_per_it_median"], 4),
                       reserved_first_mib=round(r["reserved_first_mib"]), reserved_last_mib=round(r["reserved_last_mib"]),
                       train_min=round(r["train_seconds"] / 60, 1)))
if e_rows:
    write("e2e", e_rows, "End-to-end training (yolo26n-seg from COCO-pretrained weights, 3 epochs, AMP, deterministic)")
(outd / "tables.md").write_text("# COCO-seg result tables (generated by scripts/summarize.py)\n\n" + "".join(md))
print("".join(md))
