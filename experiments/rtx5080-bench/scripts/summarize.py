"""Markdown tables for the PR reply from one results directory (run_all.sh or run_long.sh output).
usage: python summarize.py RESULTS_DIR [OUT_NAME]   -> RESULTS_DIR/OUT_NAME (default tables.md; also printed)
v2 (pass 2): s/it with 4 decimals; the nvidia-smi peak column is left out of the training table (it is bimodal across
repeats of the same arm and follows how many 0.5 s poller samples landed on a peak, so its median is not comparable
across arms; per-run values are listed apart, labelled as such); PR v3 route checks; synthetic per-call tables."""

import collections
import json
import statistics as stx
import sys
from pathlib import Path

R = Path(sys.argv[1])
OUT_NAME = sys.argv[2] if len(sys.argv) > 2 else "tables.md"
md = []
f2 = lambda x, n=2: "" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))
med = lambda v: stx.median(v) if v else None


def J(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def table(title, cols, rows, note=""):
    if not rows:
        return
    md.append(f"### {title}\n\n" + (f"{note}\n\n" if note else ""))
    md.append("| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n")
    md.extend("| " + " | ".join(f2(r.get(c)) if not isinstance(r.get(c), str) else r[c] for c in cols) + " |\n"
              for r in rows)
    md.append("\n")


env, man = J(R / "env.json") or {}, J(R / "MANIFEST.json") or {}
idles = [J(p) for p in sorted((R / "logs").glob("idle_*.json"))] + \
        [J(p) for p in sorted((R / "train_ab/logs").glob("idle_*.json"))]
shared = [i["tag"] for i in idles if i and not i.get("idle")]
md.append(f"## Benchmark of PR #27495 on {env.get('gpu', 'unknown GPU')} ({R.name})\n\n")
if R.name.startswith("dry") or "5080" not in str(env.get("gpu", "")):
    md.append("**DRY RUN / not the RTX 5080: harness check only, timings are not results.**\n\n")
rc_ = J(R / "run_config.json")  # written by run_all.sh; absent in older runs, which were coco128-seg at 640, batch 8
md.append(f"- dataset `{Path(rc_['data']).name}`, imgsz {rc_['imgsz']}, batch {rc_['batch']}, weights "
          f"`{Path(rc_['weights']).name}`\n" if rc_ else "- dataset `coco128-seg.yaml` (run_config.json absent: default "
          "run), imgsz 640, batch 8\n")
if env:
    md.append(f"- {env.get('gpu')} ({env.get('gpu_total_memory_gib')} GiB), driver {env.get('driver')}, "
              f"torch {env.get('torch')} (CUDA {env.get('cuda_torch')}), Python {env.get('python')}, {env.get('os')}\n")
if man:
    c = man.get("commits", {})
    md.append(f"- main `{c.get('main', '')[:10]}`, PR head `{c.get('pr', '')[:10]}`, rec = sync-study prototype "
              f"(PR file at a49c25ce7 + flags early, lazy_mem, rb_noitem, hoist2_rb, xfer2, no_unique)\n")
    if c.get("orig"):
        md.append(f"- orig `{c['orig'][:10]}` = upstream tal.py before the #27435 merge (= v8.4.220's, the paper's "
                  "'original' arm), run in the main tree; differs from main by the #27435 line only\n")
    if c.get("v3"):
        md.append(f"- PR v3 `{c['v3'][:10]}` (arms/tal_v3.py; route labels from arms/tal_v3_routes.py)\n")
    md.append("- tal.py sha256: " + ", ".join(f"{k} `{v[:12]}`" for k, v in man.get("tal_sha256", {}).items()) + "\n")
md.append(f"- GPU idle checks: {len(idles)}, not idle: {len(shared)}" +
          (f" -> **results flagged as shared GPU** ({', '.join(shared[:6])})" if shared else "") + "\n\n")

# ---- route check
rc = J(R / "route_check.json")
if rc:
    s = rc["summary"]
    md.append(f"Route-logging copy: strip test {'passed' if s['strip_ok'] else 'FAILED'}; outputs bit-identical to the "
              f"plain PR file on {s['cases']} cases: {s['routes_equal_pr']}; PR == main on all: {s['pr_equal_main']}; "
              f"rec == main on all: {s['rec_equal_main']}; routes over the check cases: {s['routes']}\n\n")
    if "orig_equal_main" in s:
        md.append(f"orig (pre-#27435) == main on all {s['cases']} check cases: **{s['orig_equal_main']}**"
                  + (f"; NOT equal on: {s['orig_not_equal_main']}" if s["orig_not_equal_main"] else "") + "\n\n")
    if "v3_equal_main" in s:
        md.append(f"PR v3: route-logging copy bit-identical to plain v3 on all cases: {s['routes_equal_v3']}; v3 == main "
                  f"on all: {s['v3_equal_main']}; v3 routes: {s['v3_routes']}; cases where v3's route differs from the "
                  f"PR's: {s['v3_route_differs_from_pr'] or 'none'}\n\n")

# ---- replay
for amp in (1, 0):
    d = J(R / f"replay_amp{amp}.json")
    if not d:
        continue
    S, rows_ = d["summary"], d["rows"]
    base = S["main"]["ev_med_median_over_calls"]
    base_o = S.get("orig", {}).get("ev_med_median_over_calls")
    rows = []
    for n, s in S.items():
        rows.append(dict(arm=n, routes="; ".join(f"{k} {v}" for k, v in s["routes"].items()),
                         ms_median=s["ev_med_median_over_calls"], ms_min=s["ev_min_median_over_calls"],
                         ms_mean_of_min=s["ev_min_mean_over_calls"], ret_ms=s["ret_med_median_over_calls"],
                         wall_ms=s["wall_med_median_over_calls"],
                         x_main=(base / s["ev_med_median_over_calls"]) if s["ev_med_median_over_calls"] else None,
                         x_orig=(base_o / s["ev_med_median_over_calls"]) if base_o and s["ev_med_median_over_calls"] else None,
                         peak_mib=s["peak_mib_median"], peak_mib_max=s["peak_mib_max"],
                         equal="yes" if s["equal_all"] else "**NO**"))
    K = [r["pr_record"].get("K") for r in rows_ if r["pr_record"].get("K") is not None]
    W = [r["pr_record"].get("work") for r in rows_ if r["pr_record"].get("work") is not None]
    npx = {r["pr_record"].get("npx") for r in rows_}
    table(f"Per-call replay, {'AMP' if amp else 'FP32'} ({len(rows_)} captured training calls, {d['meta']['rounds']} "
          "interleaved rounds)", ["arm", "routes", "ms_median", "ms_min", "ms_mean_of_min", "ret_ms", "wall_ms",
                                  "x_main"] + (["x_orig"] if base_o else []) + ["peak_mib", "peak_mib_max", "equal"], rows,
          "ms = CUDA-event span of one call (median over calls of the per-call median / minimum); ret = host time until "
          "the call returns; wall = until the device is drained; x_main = main ms / arm ms (>1 is faster); x_orig = orig "
          "(pre-#27435) ms / arm ms; peak = "
          "allocation increase during the call; equal = every timed call bit-identical to main. PR inputs: K "
          f"{min(K) if K else ''}..{max(K) if K else ''}, npx {sorted(npx)}, work {min(W) if W else ''}..{max(W) if W else ''}.")

# ---- profile
for amp in (1, 0):
    d = J(R / f"profile/profile_amp{amp}.json")
    if not d:
        continue
    rows = []
    for n, s in d["summary"].items():
        rows.append(dict(arm=n, routes="; ".join(f"{k} {v}" for k, v in s["routes"].items()), syncs=s.get("syncs"),
                         sync_debug=s.get("sync_debug"), sync_wait_ms=s.get("sync_wait_ms"),
                         sync_ops_ms=s.get("sync_ops_ms"), cpu_side_ms=s.get("cpu_side_ms"),
                         gpu_kernel_ms=s.get("gpu_kernel_ms"), aten=s.get("aten"), launches=s.get("launches"),
                         driver_launches=s.get("driver_launches"),
                         DtoH=s.get("memcpy_DtoH"), HtoD_pageable=s.get("memcpy_HtoD_pageable"),
                         unclassified="; ".join(f"{k} {v}" for k, v in s.get("unclassified", {}).items()) or "-"))
    table(f"Profiler split per call, {'AMP' if amp else 'FP32'} ({d['meta']['ncases']} calls, medians)",
          ["arm", "routes", "syncs", "sync_debug", "sync_wait_ms", "sync_ops_ms", "cpu_side_ms", "gpu_kernel_ms",
           "aten", "launches", "driver_launches", "DtoH", "HtoD_pageable", "unclassified"], rows,
          "syncs = cudaStreamSynchronize per call (sync study on GB10: main 5, PR 14 AMP row-block / 6 FP32 dense, "
          "rec 5); sync_debug = synchronizing calls flagged by torch sync-debug mode; sync_wait = host time blocked in "
          "syncs; sync_ops = host time of ops that read device values (item, nonzero, unique, bincount, D2H copies); "
          "cpu_side = profiled host time minus sync_wait. Profiler overhead inflates host times.")
    sites = {n: s.get("sync_sites_first_case", {}) for n, s in d["summary"].items()}
    md.append("<details><summary>Sync sites (first case)</summary>\n\n```\n" + "\n".join(
        f"{n}: " + "; ".join(f"{k}x {v}" for v, k in sorted(st_.items())) for n, st_ in sites.items()) + "\n```\n</details>\n\n")

# ---- synthetic per-call (pass 2)
for amp in (1, 0):
    d = J(R / f"synth_amp{amp}.json")
    if not d:
        continue
    names = list(d["summary"])
    ok = [r for r in d["rows"] if "skipped" not in r]
    cuda_ = str(d["meta"].get("device", "")).startswith("cuda")
    key = "ev" if cuda_ else "wall"
    rows = []
    for r in ok:
        base = r[f"{key}_med"]["main"]
        base_o = r[f"{key}_med"].get("orig")
        x = dict(case=r["case"], K=r["pr_record"].get("K"), rounds=r["rounds_done"],
                 routes="; ".join(f"{n} {r['route'].get(n)}" for n in names if n != "main"))
        for n in names:
            m, lo = r[f"{key}_med"][n], r[f"{key}_min"][n]
            x[f"{n}_ms"] = "" if m is None else f"{m:.3f} / {lo:.3f}"
            if n != "main":
                x[f"{n}_x"] = (base / m) if (m and base) else None
            if n != "orig" and "orig" in names:
                x[f"{n}_xo"] = (base_o / m) if (m and base_o) else None
            pk = r["peak_mib"].get(n)
            x[f"{n}_peak"] = None if pk is None else float(pk)
        x["equal"] = "yes" if all(r["equal"].values()) else "**NO** " + ",".join(n for n in names if not r["equal"][n])
        x["oom"] = "; ".join(f"{n} {v}" for n, v in r["oom"].items() if v) or "-"
        rows.append(x)
    cols = ["case", "K", "rounds", "routes"] + [f"{n}_ms" for n in names] + [f"{n}_x" for n in names if n != "main"] + \
           ([f"{n}_xo" for n in names if n != "orig"] if "orig" in names else []) + \
           [f"{n}_peak" for n in names] + ["equal", "oom"]
    skipped = [r["case"] for r in d["rows"] if "skipped" in r]
    table(f"Synthetic per-call, {'AMP' if amp else 'FP32'} ({len(ok)} workloads, {d['meta']['rounds']} interleaved rounds"
          f"{', skipped: ' + ', '.join(skipped) if skipped else ''})", cols, rows,
          f"case = kind,imgsz,batch (synth.gen, seed 0); ms = {'CUDA-event' if cuda_ else 'host wall'} median / min of "
          "one call; <arm>_x = main median / arm median (>1 is faster); <arm>_xo = orig (pre-#27435) median / arm "
          "median; peak = allocation increase during the call "
          "(MiB); routes from the route-logging copies (pr, v3) and rec's TRACE; equal = every call of every arm "
          "bit-identical to main; K = anchor-gt pairs routed (PR record).")

# ---- training A/B (short or long)
runs = {}
for p in sorted((R / "train_ab/runs").glob("*/result.json")):
    runs[p.parent.name] = (J(p), p.parent)
if runs:
    try:
        import torch
    except ImportError:
        torch = None
    groups = collections.defaultdict(list)
    for tag, (r, d) in runs.items():
        if not tag.endswith("_label"):
            groups[(r["arm"], r["amp"])].append((tag, r, d))
    order = ["orig", "main", "pr", "rec", "v3"]
    rows = []
    for (arm, amp), lst in sorted(groups.items(), key=lambda x: (-x[0][1], order.index(x[0][0]) if x[0][0] in order
                                                                 else 9, x[0][0])):
        sp = [r["s_per_it_median"] for _, r, _ in lst if r["s_per_it_median"]]
        fm = lst[0][1]["final_metrics"]
        rows.append(dict(arm=arm, amp=amp, repeats=len(lst), s_it_median=med(sp), s_it_runs="; ".join(f"{x:.4f}" for x in sp),
                         timed_it=lst[0][1]["timed_iterations"],
                         torch_alloc_mib=med([r["torch_max_alloc_mib"] for _, r, _ in lst if r["torch_max_alloc_mib"]]),
                         torch_reserved_mib=med([r["torch_max_reserved_mib"] for _, r, _ in lst if r["torch_max_reserved_mib"]]),
                         call_ms=med([r["call_ms_median_train"] for _, r, _ in lst if r["call_ms_median_train"]]),
                         call_ms_per_it=med([r["call_ms_sum_train_per_it"] for _, r, _ in lst]),
                         mask_map=fm.get("metrics/mAP50-95(M)"), box_map=fm.get("metrics/mAP50-95(B)"),
                         shared="yes" if any(r["gpu_shared"] for _, r, _ in lst) else "no"))
    ref_s = {(x["arm"], x["amp"]): x["s_it_median"] for x in rows}
    has_orig = any(x["arm"] == "orig" for x in rows)
    for x in rows:
        m, b, o = x["s_it_median"], ref_s.get(("main", x["amp"])), ref_s.get(("orig", x["amp"]))
        x["x_main"] = (b / m) if (m and b) else None
        x["x_orig"] = (o / m) if (m and o) else None
        x["s_it_median"] = f"{m:.4f}" if m is not None else ""
    table("Training A/B (YOLO().train, the `yolo segment train` path)",
          ["arm", "amp", "repeats", "s_it_median", "s_it_runs", "x_main"] + (["x_orig"] if has_orig else []) +
          ["timed_it", "torch_alloc_mib", "torch_reserved_mib", "call_ms", "call_ms_per_it", "mask_map", "box_map",
           "shared"], rows,
          "s/it = median time between consecutive batch starts after the warm-up iterations (per run; s_it_median = "
          "median over repeats), 4 decimals; x_main / x_orig = main / orig (pre-#27435) s_it_median over the arm's "
          "(>1 is faster); memory = torch peak allocated / reserved over training epochs (the "
          "nvidia-smi peak is not in this table, see below); call_ms = median CUDA-event time of one pair_overlaps call in timed training iterations; "
          "call_ms_per_it = summed pair_overlaps time per iteration; mAP = final validation of the run.")

    smi_rows = []
    for (arm, amp), lst in sorted(groups.items(), key=lambda x: (-x[0][1], order.index(x[0][0]) if x[0][0] in order
                                                                 else 9, x[0][0])):
        smi_rows.append(dict(arm=arm, amp=amp, smi_peak_mib_per_run="; ".join(
            f"{t.rsplit('_', 1)[-1]} {r['smi_own_peak_mib']:.0f}" if r["smi_own_peak_mib"] else f"{t.rsplit('_', 1)[-1]} -"
            for t, r, _ in sorted(lst, key=lambda z: z[0]))))
    table("nvidia-smi process peak per run (NOT comparable across arms)", ["arm", "amp", "smi_peak_mib_per_run"],
          smi_rows, "Polled every 0.5 s. The values are bimodal across repeats of the same arm (e.g. main AMP 0 r1 vs "
          "r2) and follow how many poller samples landed on a short peak, so a median or an arm-to-arm difference of "
          "this column says nothing about the arms. Use torch_alloc_mib / torch_reserved_mib above.")

    # identity: warm-up outputs, weights, losses vs main r1 of the same AMP setting; same-arm repeats = floor
    id_rows = []
    for amp in sorted({k[1] for k in groups}, reverse=True):
        ref = next(((t, r, d) for t, r, d in groups.get(("main", amp), []) if t.endswith("_r1")), None)
        if not ref:
            continue
        ro = torch.load(ref[2] / "warmup_outputs.pt", weights_only=False) if torch else []
        for tag, (r, d) in sorted(runs.items()):
            if r["amp"] != amp or tag == ref[0]:
                continue
            eq = None
            if torch and (d / "warmup_outputs.pt").exists():
                o = torch.load(d / "warmup_outputs.pt", weights_only=False)
                same = lambda x, y: x.dtype == y.dtype and x.shape == y.shape and torch.equal(
                    x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8))
                eq = sum(same(x[1], y[1]) for x, y in zip(o, ro))
                eq = f"{eq}/{min(len(o), len(ro))}"
            loss_keys = [k for k in (r["results_csv"][0] if r["results_csv"] else {}) if "loss" in k]
            losses_eq = [x[k] for x in r["results_csv"] for k in loss_keys] == \
                        [x[k] for x in ref[1]["results_csv"] for k in loss_keys]
            id_rows.append(dict(run=tag, vs=ref[0], warmup_calls_bit_equal=eq or "-",
                                results_csv_losses_equal="yes" if losses_eq else "no",
                                last_pt_equal="yes" if r["weights_sha256"].get("last.pt") == ref[1]["weights_sha256"].get(
                                    "last.pt") else "no"))
    table("Training identity against main (run 1 of the same AMP setting)",
          ["run", "vs", "warmup_calls_bit_equal", "results_csv_losses_equal", "last_pt_equal"], id_rows,
          "Same-arm repeats (main_r2, main_r3) give the determinism floor: if they already differ, a cross-arm "
          "difference is ordinary nondeterminism; the per-call replay above is the authoritative bit-identity test. "
          "pr_routes label runs use the route-logging PR copy.")

    # route labels from the instrumented label run and from rec's own trace
    lab_rows = []
    for tag, (r, d) in sorted(runs.items()):
        if r.get("route_log") and r["call_ms_by_route"]:
            for k, v in sorted(r["call_ms_by_route"].items()):
                lab_rows.append(dict(run=tag, route=k, calls=v["n"], ms_median=v["median"], ms_min=v["min"]))
    table("pair_overlaps routes in training (timed iterations; PR from the route-logging label run, rec from its "
          "own trace)", ["run", "route", "calls", "ms_median", "ms_min"], lab_rows)

out = "".join(md)
(R / OUT_NAME).write_text(out)
print(out)
