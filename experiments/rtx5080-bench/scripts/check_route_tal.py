"""Prove the route-logging copy returns the same bytes as the plain PR tal.py, and report the route of every call.

1. Strip test: removing the '# ROUTE-LOG' lines from arms/tal_pr_routes.py reproduces arms/tal_pr.py byte for byte.
2. Output test: on captured real calls (their own autocast flag) and on synthetic workloads that reach the crop-window,
   row-block (CUDA, AMP) and dense routes, the instrumented output equals the plain PR output bit for bit
   (dtype, shape, uint8 view); both are also compared with main and 'rec'.
3. If arms/tal_v3.py exists (pass 2): the same strip and output tests for arms/tal_v3_routes.py, v3 == main on every
   case, and the cases where v3's route differs from the PR's (v3 should keep the PR's routes).
usage: python check_route_tal.py OUT.json [--cap cap_amp1.pt --cap cap_amp0.pt] [--synth "small,640,8;..."]
       [--device cuda] [--ncases 0 (= all)]
"""

import argparse
import collections
import hashlib

import torch

from common import ARMS_DIR, autocast_ctx, dump_json, load_cases, route_copies, same_bits, std_arms
from make_route_tal import strip
from synth import gen

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--cap", action="append", default=[])
ap.add_argument("--synth", default="few,640,8;small,640,8;medium,640,8;large,640,8;mixed,640,8;huge,640,8;"
                                   "small,1280,4;huge,1280,4")
ap.add_argument("--device", default="cuda")
ap.add_argument("--ncases", type=int, default=0)
a = ap.parse_args()
dev = a.device

plain, routed = (ARMS_DIR / "tal_pr.py").read_text(), (ARMS_DIR / "tal_pr_routes.py").read_text()
h = lambda s: hashlib.sha256(s.encode()).hexdigest()
strip_ok = strip(routed) == plain
print(f"STRIP {'OK' if strip_ok else 'FAIL'} tal_pr={h(plain)[:16]} stripped={h(strip(routed))[:16]}")

V3 = (ARMS_DIR / "tal_v3.py").exists()  # PR v3 (pass 2): same strip and output tests on its own route-logging copy
if V3:
    p3, r3 = (ARMS_DIR / "tal_v3.py").read_text(), (ARMS_DIR / "tal_v3_routes.py").read_text()
    strip_ok_v3 = strip(r3) == p3
    strip_ok &= strip_ok_v3
    print(f"STRIP_V3 {'OK' if strip_ok_v3 else 'FAIL'} tal_v3={h(p3)[:16]} stripped={h(strip(r3))[:16]}")
ORIG = (ARMS_DIR / "tal_orig.py").exists()  # pass 3: pre-#27435 upstream tal.py, compared with main on every case
arms, R = std_arms(["main", "pr", "rec"] + (["v3"] if V3 else []) + (["orig"] if ORIG else []))
R3 = route_copies(["v3"], arms["main"].mod).get("v3") if V3 else None
cases = []
for f in a.cap:
    for c in load_cases(f, dev, a.ncases or None):
        c["name"] = f"{f.split('/')[-1].split('.')[0]}:{c['name']}"
        cases.append(c)
amps = (1, 0) if dev.startswith("cuda") else (0,)
for spec in [s for s in a.synth.split(";") if s]:
    k, im, bs = spec.split(",")
    c = gen(k, int(bs), int(im), 0, dev)
    for amp in amps:
        cases.append(dict(name=f"synth:{spec}:amp{amp}", state=c["state"], args=c["args"], autocast=bool(amp)))

rows = []
for c in cases:
    with autocast_ctx(dev, c["autocast"]):
        outs = {n: arm(arm.make(c["state"]), c["args"]) for n, arm in arms.items()}
        R.drain_route()
        o_r = R(R.make(c["state"]), c["args"])
    label, recs = R.drain_route()
    _, _ = arms["rec"].drain_route()
    r = dict(case=c["name"], autocast=bool(c["autocast"]), route=label, record=recs[0] if recs else {},
             routes_equal_pr=same_bits(o_r, outs["pr"]), pr_equal_main=same_bits(outs["pr"], outs["main"]),
             rec_equal_main=same_bits(outs["rec"], outs["main"]))
    if ORIG:
        r["orig_equal_main"] = same_bits(outs["orig"], outs["main"])
    if V3:
        R3.drain_route()
        with autocast_ctx(dev, c["autocast"]):
            o_3 = R3(R3.make(c["state"]), c["args"])
        lab3, recs3 = R3.drain_route()
        r.update(route_v3=lab3, record_v3=recs3[0] if recs3 else {}, routes_equal_v3=same_bits(o_3, outs["v3"]),
                 v3_equal_main=same_bits(outs["v3"], outs["main"]), v3_route_same_as_pr=lab3 == label)
    rows.append(r)
    print(f"{r['case']:34s} route={label:9s} routes==pr {r['routes_equal_pr']}  pr==main {r['pr_equal_main']}  "
          f"rec==main {r['rec_equal_main']}  K={r['record'].get('K')} npx={r['record'].get('npx')} "
          f"work={r['record'].get('work')} dtype={r['record'].get('dtype')}" + (
              f"  orig==main {r['orig_equal_main']}" if ORIG else "") + (
              f"  | v3 route={r['route_v3']} routes==v3 {r['routes_equal_v3']} v3==main {r['v3_equal_main']}" if V3 else ""),
          flush=True)
summ = dict(strip_ok=strip_ok, cases=len(rows), routes_equal_pr=all(r["routes_equal_pr"] for r in rows),
            pr_equal_main=all(r["pr_equal_main"] for r in rows), rec_equal_main=all(r["rec_equal_main"] for r in rows),
            routes=dict(collections.Counter(r["route"] for r in rows)),
            **(dict(routes_equal_v3=all(r["routes_equal_v3"] for r in rows), v3_equal_main=all(r["v3_equal_main"] for r in rows),
                    v3_routes=dict(collections.Counter(r["route_v3"] for r in rows)),
                    v3_route_differs_from_pr=[r["case"] for r in rows if not r["v3_route_same_as_pr"]]) if V3 else {}),
            **(dict(orig_equal_main=all(r["orig_equal_main"] for r in rows),
                    orig_not_equal_main=[r["case"] for r in rows if not r["orig_equal_main"]]) if ORIG else {}),
            torch=torch.__version__, device=dev)
print("ROUTE_CHECK", summ)
dump_json(dict(summary=summ, rows=rows), a.out)
ok = strip_ok and summ["routes_equal_pr"] and (not V3 or (summ["routes_equal_v3"] and summ["v3_equal_main"]))
raise SystemExit(0 if ok else 1)
