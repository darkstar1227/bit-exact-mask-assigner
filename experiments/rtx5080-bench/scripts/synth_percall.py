"""Synthetic per-call timing (pass 2): main vs PR vs rec vs PR v3 on synth.gen workloads that reach the crop-window
route (small, mixed, tiny) and the row-block / dense routes (few, medium, large, huge).

Per workload (kind, imgsz, batch) and AMP setting: every arm runs `warmup + rounds` calls, the arm order shuffled
every round (fixed RNG seed); CUDA events around each call (GPU span), host wall time until return and until drained.
Every call (warm-up included) is compared bit for bit with main's output on the same inputs (dtype, shape, uint8
view; outside the timed window). Peak = max_memory_allocated increase over the allocation before the call, one
separate pass per arm after empty_cache. Routes from untimed calls: the route-logging copies for pr and v3
(arms/tal_<arm>_routes.py), rec's own TRACE, 'dense' for main. Inputs are synthetic only (synth.gen, seed 0; 'tiny'
is the count/side range of experiments/synthetic-percall/scripts/bench.py, added here so synth.py stays verbatim).
An out-of-memory call is recorded (oom) and the workload continues with the other arms; a workload whose timing loop
passes --case_cap_s seconds stops early (rounds_done < rounds) so the total stays bounded.
usage: python synth_percall.py --out synth_amp1.json --amp 1 [--cases "small,640,8;..."] [--rounds 30] [--warmup 3]
       [--arms main,pr,rec,v3] [--device cuda] [--case_cap_s 60]
exit 0 if every arm's every call is bit-identical to main (OOM calls excepted, listed), 2 otherwise.
"""

import argparse
import collections
import random
import statistics as stx
import time

import torch

import synth
from common import (autocast_ctx, dump_json, label_routes, route_copies, same_bits, smi_snapshot, std_arms, sync)

synth.KINDS.setdefault("tiny", ((330, 330), (8, 20)))  # bench.py's 'tiny': 330 objects of 8-20 px per image
DEFAULT = ("small,640,8;mixed,640,8;tiny,640,8;few,640,8;medium,640,8;large,640,8;huge,640,8;small,640,16;"
           "large,640,16")

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--amp", type=int, default=1)
ap.add_argument("--cases", default=DEFAULT)
ap.add_argument("--arms", default="main,pr,rec,v3")
ap.add_argument("--rounds", type=int, default=30)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--device", default="cuda")
ap.add_argument("--case_cap_s", type=float, default=60)
a = ap.parse_args()
dev = a.device
cuda = dev.startswith("cuda")
amp = bool(a.amp) and cuda  # CPU: FP32 only (CPU autocast is outside the exact domain by design)
arms, R = std_arms(a.arms.split(","))
names = list(arms)
RC = {"pr": R, **route_copies([n for n in names if n != "pr"], arms["main"].mod)}
rng = random.Random(0)
smi0 = smi_snapshot() if cuda else {}
OOM = torch.cuda.OutOfMemoryError if cuda else type("NoOOM", (Exception,), {})  # CPU: every error propagates


def free():
    if cuda:
        torch.cuda.empty_cache()


rows = []
t_all = time.perf_counter()
for spec in [s for s in a.cases.split(";") if s]:
    kind, im, bs = spec.split(",")
    t_gen = time.perf_counter()
    c = synth.gen(kind, int(bs), int(im), 0, dev)
    t_gen = time.perf_counter() - t_gen
    st, args = c["state"], c["args"]
    oom, eq = {n: 0 for n in names}, {n: True for n in names}
    route, recs, ref = {}, {}, None
    try:
        with autocast_ctx(dev, amp):
            ref = arms["main"](arms["main"].make(st), args)
            route, recs = label_routes(arms, RC, st, args)
    except OOM:
        oom["main"] += 1
    if ref is None:  # main itself does not fit: nothing to compare against
        free()
        rows.append(dict(case=spec, kind=kind, imgsz=int(im), batch=int(bs), amp=int(amp), skipped="main OOM", oom=oom))
        print(f"{spec} amp{int(amp)} SKIPPED (main OOM)", flush=True)
        continue
    objs = {n: arm.make(st) for n, arm in arms.items()}
    ts = {n: dict(ev=[], ret=[], wall=[]) for n in names}
    t0c, done = time.perf_counter(), 0
    for rnd in range(a.warmup + a.rounds):
        for n in rng.sample(names, len(names)):
            sync(dev)
            try:
                with autocast_ctx(dev, amp):
                    if cuda:
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                    t0 = time.perf_counter()
                    o = arms[n](objs[n], args)
                    t1 = time.perf_counter()
                    if cuda:
                        e1.record()
                sync(dev)
            except OOM:
                oom[n] += 1
                arms[n].drain_route()
                free()
                continue
            t2 = time.perf_counter()
            arms[n].drain_route()
            eq[n] &= same_bits(o, ref)
            del o
            if rnd >= a.warmup:
                ts[n]["ret"].append((t1 - t0) * 1e3)
                ts[n]["wall"].append((t2 - t0) * 1e3)
                if cuda:
                    ts[n]["ev"].append(e0.elapsed_time(e1))
        done = max(0, rnd + 1 - a.warmup)
        if time.perf_counter() - t0c > a.case_cap_s and rnd >= a.warmup:
            break
    peak = {}
    for n in names:
        if not cuda:
            peak[n] = None
            continue
        sync(dev)
        free()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        try:
            with autocast_ctx(dev, amp):
                o = arms[n](objs[n], args)
            sync(dev)
            peak[n] = (torch.cuda.max_memory_allocated() - base) / 2**20
            del o
        except OOM:
            oom[n] += 1
            peak[n] = None
        arms[n].drain_route()
    f = lambda v, g: g(v) if v else None
    rec_pr = recs.get("pr") or {}
    r = dict(case=spec, kind=kind, imgsz=int(im), batch=int(bs), amp=int(amp), dtype_out=str(ref.dtype),
             topk=st["topk"], n_max_boxes=st["n_max_boxes"], pairs=int(args[0][0].numel()),
             rounds_done=done, gen_s=round(t_gen, 2), case_s=round(time.perf_counter() - t0c, 2),
             route=route, route_records={n: {k: v.get(k) for k in ("route", "reason", "K", "N", "npx", "work", "windows",
                                                                    "dtype", "chunks")} for n, v in recs.items() if v},
             pr_record={k: rec_pr.get(k) for k in ("K", "N", "npx", "work", "m0", "G", "dtype", "reason", "chunks")},
             equal=eq, oom=oom, peak_mib=peak,
             **{f"{k}_{s}": {n: f(ts[n][k], g) for n in names} for k in ("ev", "ret", "wall")
                for s, g in (("min", min), ("med", stx.median))})
    rows.append(r)
    key = "ev" if cuda else "wall"
    print(f"{spec:14s} amp{int(amp)} K={rec_pr.get('K')} rounds={done} " + " ".join(f"r_{n}={route.get(n)}" for n in names
                                                                                    if n != "main") + " | " + " ".join(
        f"{n}:{r[key + '_min'][n] or 0:.3f}/{r[key + '_med'][n] or 0:.3f}"
        f"{'' if eq[n] else ' NEQ!'}{f' OOMx{oom[n]}' if oom[n] else ''}" for n in names), flush=True)
    del ref, objs, c, args
    free()

done_rows = [r for r in rows if "skipped" not in r]
summ = {n: dict(equal_all=all(r["equal"][n] for r in done_rows), oom_calls=sum(r["oom"][n] for r in rows),
                routes=dict(collections.Counter(r["route"].get(n, "?") for r in done_rows))) for n in names}
meta = dict(device=dev, amp=int(amp), rounds=a.rounds, warmup=a.warmup, case_cap_s=a.case_cap_s, seed=0,
            total_s=round(time.perf_counter() - t_all, 1), torch=torch.__version__,
            gpu=torch.cuda.get_device_name() if cuda else dev,
            arms={n: dict(path=arms[n].path.split("/")[-1], sha256=arms[n].sha256, kind=arms[n].kind) for n in names},
            route_copies={n: RC[n].sha256 for n in RC if n in names},
            kinds={k: synth.KINDS[k] for k in sorted({r["kind"] for r in rows})},
            smi_before=smi0, smi_after=smi_snapshot() if cuda else {})
dump_json(dict(meta=meta, summary=summ, rows=rows), a.out)
print("SYNTH", {n: (summ[n]["equal_all"], summ[n]["oom_calls"], summ[n]["routes"]) for n in names},
      f"total_s={meta['total_s']}", flush=True)
raise SystemExit(0 if all(summ[n]["equal_all"] for n in names) else 2)
