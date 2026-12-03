"""Real training A/B: main vs PR vs rec (+ variants), AMP on and off, N repeats in interleaved order.

Each run is a fresh process (train_worker.py) whose PYTHONPATH is the arm's tree, so the timed tal.py is the
unmodified file of that arm. Order: repeat r runs both AMP settings (starting AMP on for even r, off for odd r) and,
inside each, the arms rotated by r. Before every run the GPU idle check runs (gpu_idle.py; never touches other
processes); a busy GPU aborts the driver unless ALLOW_BUSY=1, in which case the run is flagged.
After the timed runs, one untimed route-label run per AMP setting uses the route-logging PR tree (pr_routes) to label
each PR call (dense / rowblock / crop / mixed); same seed and data, so call i matches call i of the PR runs whenever
training is deterministic (checked by comparing warm-up outputs).
Variants: --variant name=path[:flags]. A tal.py-like file without flags becomes its own tree (copy of trees/main with
that tal.py, timed pristine); a file with a module-level pair_overlaps, or a tal-like file with flags, is injected into
the main tree by the worker (a thin wrapper, a few microseconds per call).
usage: python train_ab.py --data D.yaml --weights W.pt --out DIR [--arms main,pr,rec] [--amp 1,0] [--repeats 3]
       [--epochs 5] [--labels 1] [--variant ...] [worker options: --imgsz --batch --workers --seed --warmup_it
       --fraction --device]
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from common import B, parse_arm_spec

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--arms", default="main,pr,rec")
ap.add_argument("--variant", action="append", default=[])
ap.add_argument("--amp", default="1,0")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--labels", type=int, default=1)
ap.add_argument("--idle_check", type=int, default=1)
a, worker_args = ap.parse_known_args()
out = Path(a.out).resolve()
(out / "logs").mkdir(parents=True, exist_ok=True)
S = Path(__file__).resolve().parent
amps = [int(x) for x in a.amp.split(",")]

trees = {n: (n, "") for n in a.arms.split(",")}  # arm -> (tree, inject)
for spec in a.variant:
    name, path, flags = parse_arm_spec(spec)
    src = Path(path).read_text()
    if "class SegTaskAlignedAssigner" in src and flags is None:  # runs pristine as its own tree
        t = out / "trees" / name
        if not t.exists():
            shutil.copytree(B / "trees/main", t)
            shutil.copy(path, t / "ultralytics/utils/tal.py")
        trees[name] = (str(t), "")
    else:
        trees[name] = ("main", spec.split("=", 1)[1])
names = list(trees)


def run(tag, arm, amp, tree, inject):
    if a.idle_check:
        rc = subprocess.run([sys.executable, str(S / "gpu_idle.py"), "--out", str(out / "logs" / f"idle_{tag}.json"),
                             "--tag", tag]).returncode
        if rc != 0:
            sys.exit(f"GPU busy before {tag}; aborting (set ALLOW_BUSY=1 to run anyway, results flagged)")
    tdir = Path(tree) if os.path.isabs(tree) else B / "trees" / tree
    keep = [x for x in os.environ.get("PYTHONPATH", "").split(":") if x and "/trees/" not in x and x != str(S)]
    env = dict(os.environ, PYTHONPATH=":".join([str(tdir), str(S), *keep]), PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, str(S / "train_worker.py"), "--arm", arm, "--tree", str(tdir), "--data", a.data,
           "--weights", a.weights, "--amp", str(amp), "--out_dir", str(out / "runs" / tag), *worker_args]
    if inject:
        cmd += ["--inject", inject]
    print(f"== {tag} start", flush=True)
    with open(out / "logs" / f"{tag}.log", "w") as f:
        rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    tail = [x for x in open(out / "logs" / f"{tag}.log").read().splitlines() if x.startswith("TRAIN_RESULT")]
    print(f"   rc={rc} {tail[-1][:300] if tail else ''}", flush=True)
    return rc


fails = 0
for r in range(a.repeats):
    for amp in (amps if r % 2 == 0 else amps[::-1]):
        k = r % len(names)
        for arm in names[k:] + names[:k]:
            tree, inj = trees[arm]
            fails += run(f"{arm}_amp{amp}_r{r + 1}", arm, amp, tree, inj) != 0
if a.labels and "pr" in names:
    for amp in amps:
        fails += run(f"prroutes_amp{amp}_label", "pr_routes", amp, "pr_routes", "") != 0
print(f"TRAIN_AB_DONE fails={fails}")
sys.exit(1 if fails else 0)
