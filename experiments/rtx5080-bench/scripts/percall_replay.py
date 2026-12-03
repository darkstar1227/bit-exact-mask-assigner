"""Replay captured real pair_overlaps calls: main vs PR vs rec vs optional variants, interleaved, many rounds.

Per case: every arm runs `rounds` timed calls (after `warmup` rounds) with the arm order shuffled every round
(fixed RNG seed). Times: CUDA events around the call (GPU span), host wall time until the call returns ("ret"), and
host wall time until the device is drained ("wall"). Every timed output is compared bit for bit with main's output on
the same inputs (outside the timed window). Peak = max_memory_allocated increase over the allocation before the call,
from one separate pass per arm after empty_cache. Route labels come from untimed calls: the route-logging copies for
the PR and v3 (arms/tal_<arm>_routes.py), the prototype's TRACE for rec (and for any variant that keeps one), 'dense' for main by construction.
usage: python percall_replay.py --cap cap_amp1.pt --out replay_amp1.json [--rounds 30] [--warmup 2] [--ncases 0]
       [--arms main,pr,rec[,v3]] [--variant name=path[:flag+flag]] ... [--device cuda]
"""

import argparse
import collections
import random
import statistics as stx
import time

import torch

from common import (autocast_ctx, dump_json, label_routes, load_cases, route_copies, same_bits, smi_snapshot, std_arms,
                    sync)

ap = argparse.ArgumentParser()
ap.add_argument("--cap", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--arms", default="main,pr,rec")
ap.add_argument("--variant", action="append", default=[])
ap.add_argument("--rounds", type=int, default=30)
ap.add_argument("--warmup", type=int, default=2)
ap.add_argument("--ncases", type=int, default=0)
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
dev = a.device
cuda = dev.startswith("cuda")
arms, R = std_arms(a.arms.split(","), a.variant)
RC = {"pr": R, **route_copies([n for n in arms if n != "pr"], arms["main"].mod)}  # route-logging copies (pr, v3)
names = list(arms)
cases = load_cases(a.cap, dev, a.ncases or None)
rng = random.Random(0)
smi0 = smi_snapshot() if cuda else {}
rows = []
for c in cases:
    ac = c["autocast"]
    objs = {n: arm.make(c["state"]) for n, arm in arms.items()}
    with autocast_ctx(dev, ac):
        ref = arms["main"](objs["main"], c["args"])
        route, recs = label_routes(arms, RC, c["state"], c["args"])
        rec0 = recs.get("pr") or next((v for v in recs.values() if v), {})
    ts = {n: dict(ev=[], ret=[], wall=[]) for n in names}
    eq = {n: True for n in names}
    for rnd in range(a.warmup + a.rounds):
        for n in rng.sample(names, len(names)):
            sync(dev)
            with autocast_ctx(dev, ac):
                if cuda:
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                t0 = time.perf_counter()
                o = arms[n](objs[n], c["args"])
                t1 = time.perf_counter()
                if cuda:
                    e1.record()
            sync(dev)
            t2 = time.perf_counter()
            arms[n].drain_route()
            eq[n] &= same_bits(o, ref)  # every timed call, warm-up included
            del o
            if rnd >= a.warmup:
                ts[n]["ret"].append((t1 - t0) * 1e3)
                ts[n]["wall"].append((t2 - t0) * 1e3)
                if cuda:
                    ts[n]["ev"].append(e0.elapsed_time(e1))
    peak = {}
    for n in names:
        if not cuda:
            peak[n] = None
            continue
        sync(dev)
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with autocast_ctx(dev, ac):
            o = arms[n](objs[n], c["args"])
        sync(dev)
        peak[n] = (torch.cuda.max_memory_allocated() - base) / 2**20
        arms[n].drain_route()
        del o
    st = lambda v, f: f(v) if v else None
    r = dict(case=c["name"], it=c.get("it"), autocast=ac, topk=c["state"]["topk"], bs=c["state"]["bs"],
             n_max_boxes=c["state"]["n_max_boxes"], pairs=int(c["args"][0][0].numel()), route=route,
             pr_record={k: rec0.get(k) for k in ("K", "N", "npx", "work", "fast", "m0", "G", "dtype", "reason", "chunks")},
             route_records={n: {k: v.get(k) for k in ("route", "reason", "windows", "work", "chunks")} for n, v in recs.items()
                            if v and n != "pr"},
             equal=eq, peak_mib=peak,
             **{f"{k}_{s}": {n: st(ts[n][k], f) for n in names} for k in ("ev", "ret", "wall")
                for s, f in (("min", min), ("med", stx.median))})
    rows.append(r)
    key = "ev" if cuda else "wall"
    print(f"{c['name']} ac={int(ac)} K={rec0.get('K')} " + " ".join(f"r_{n}={route[n]}" for n in names if n != "main") + " " + " ".join(
        f"{n}:{r[key + '_min'][n]:.3f}/{r[key + '_med'][n]:.3f}{'' if eq[n] else ' NEQ!'}" for n in names), flush=True)
    del ref

med = lambda v: stx.median(v) if v else None
summ = {}
for n in names:
    s = dict(equal_all=all(r["equal"][n] for r in rows), calls=len(rows),
             routes=dict(collections.Counter(r["route"][n] for r in rows)))
    for k in ("ev", "ret", "wall"):
        for q in ("min", "med"):
            v = [r[f"{k}_{q}"][n] for r in rows if r[f"{k}_{q}"][n] is not None]
            s[f"{k}_{q}_median_over_calls"] = med(v)
            s[f"{k}_{q}_mean_over_calls"] = stx.mean(v) if v else None
    pk = [r["peak_mib"][n] for r in rows if r["peak_mib"][n] is not None]
    s["peak_mib_median"], s["peak_mib_max"] = med(pk), (max(pk) if pk else None)
    summ[n] = s
meta = dict(cap=a.cap.split("/")[-1], device=dev, rounds=a.rounds, warmup=a.warmup, arms={n: dict(path=arms[n].path.split(
    "/")[-1], sha256=arms[n].sha256, kind=arms[n].kind) for n in names}, torch=torch.__version__,
    gpu=torch.cuda.get_device_name() if cuda else dev, smi_before=smi0, smi_after=smi_snapshot() if cuda else {})
dump_json(dict(meta=meta, summary=summ, rows=rows), a.out)
print("REPLAY", {n: (round(summ[n][("ev" if cuda else "wall") + "_med_median_over_calls"], 3), summ[n]["equal_all"],
                     summ[n]["routes"]) for n in names})
raise SystemExit(0 if all(summ[n]["equal_all"] for n in names) else 2)
