"""Shared helpers for the 5080 bundle: arm loading, call binding, bitwise equality, nvidia-smi parsing, sanitizing.

Bundle layout (relative to the bundle root B, the parent of this scripts/ directory):
  B/trees/<arm>/ultralytics   main | pr | rec | pr_routes  (PYTHONPATH overlays)
  B/arms/tal_<arm>.py         the same tal.py files, loadable side by side as ultralytics.utils.tal_<arm>
                              (+ tal_v3.py PR v3, tal_orig.py pre-#27435; tal_<arm>_routes.py = route-logging copies,
                              never timed)
  B/MANIFEST.json             commit ids and sha256 of every tal.py
"""

import hashlib
import importlib.util
import inspect
import json
import os
import re
import subprocess
from pathlib import Path

import torch

B = Path(__file__).resolve().parent.parent
ARMS_DIR = B / "arms"
REC_FLAGS = dict(early=True, lazy_mem=True, rb_noitem=True, hoist2_rb=True, xfer2=True, no_unique=True)  # bench.py "rec"
DENSE_ARMS = ("main", "orig")  # dense decode only, no route choice (orig = upstream tal.py before #27435)
PO_ARGS = ("indices", "gt_bboxes", "pd_bboxes", "scores", "labels", "pd_coef", "mask_scale", "proto", "gt_masks")


def manifest():
    p = B / "MANIFEST.json"
    return json.load(open(p)) if p.exists() else {}


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_module(path, name):
    """Load a file as module `name` (ultralytics.utils.tal_x resolves its relative imports in the overlay tree)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Arm:
    """One implementation of pair_overlaps. kind 'tal': a tal.py-like module (has SegTaskAlignedAssigner);
    kind 'func': a module with a module-level pair_overlaps(self, *args) called on a main-module assigner."""

    def __init__(self, name, path, main_mod=None, flags=None):
        self.name, self.path = name, str(path)
        safe = re.sub(r"\W", "_", name)
        self.mod = load_module(path, f"ultralytics.utils.tal_arm_{safe}")
        if flags is not None:
            assert hasattr(self.mod, "FLAGS"), f"{path}: flags given but the module has no FLAGS"
            self.mod.FLAGS.update({k: False for k in self.mod.FLAGS})
            self.mod.FLAGS.update(flags)
        if hasattr(self.mod, "SegTaskAlignedAssigner"):
            self.kind, self.cls, self.fn = "tal", self.mod.SegTaskAlignedAssigner, None
        elif callable(getattr(self.mod, "pair_overlaps", None)):
            assert main_mod is not None, "a function variant needs the main module"
            self.kind, self.cls, self.fn = "func", main_mod.SegTaskAlignedAssigner, self.mod.pair_overlaps
        else:
            raise ValueError(f"{path}: defines neither SegTaskAlignedAssigner nor pair_overlaps")
        self.sha256 = sha256(path)

    def make(self, state):
        A = self.cls(topk=state["topk"], num_classes=state["num_classes"], alpha=state["alpha"], beta=state["beta"],
                     eps=state["eps"])
        A.bs, A.n_max_boxes = state["bs"], state["n_max_boxes"]
        return A

    def __call__(self, A, args):
        return self.fn(A, *args) if self.fn else self.cls.pair_overlaps(A, *args)

    def drain_route(self):
        """Route label of the last call(s) and clear the module's log; '' if the module keeps none."""
        if hasattr(self.mod, "ROUTES"):  # instrumented PR copy (make_route_tal.py)
            recs = list(self.mod.ROUTES)
            self.mod.ROUTES.clear()
            return "/".join(route_label(r) for r in recs), recs
        if hasattr(self.mod, "TRACE"):  # sync-study prototype: branch per matrix-product chunk
            t = list(self.mod.TRACE)
            self.mod.TRACE.clear()
            return "/".join(t), []
        return "", []


def route_label(r):
    """One call's route from an instrumented record: empty | crop | rowblock | dense | mixed."""
    if r["route"] != "dense":
        return r["route"]
    ch = set(r.get("chunks", []))
    return "rowblock" if ch == {"rowblock"} else "dense" if ch == {"dense"} else "mixed" if ch else "dense"


def parse_arm_spec(spec):
    """'name=path[:flag+flag]' -> (name, path, flags or None)."""
    name, rest = spec.split("=", 1)
    path, _, fl = rest.partition(":")
    flags = {k: True for k in fl.split("+") if k} if fl else None
    return name, path, flags


def std_arms(names, variants=(), with_routes=True):
    """Load the standard arms (main, pr, rec) from B/arms plus any variant specs; returns dict name -> Arm."""
    main = Arm("main", ARMS_DIR / "tal_main.py")
    arms = {"main": main}
    for n in names:
        if n == "main":
            continue
        arms[n] = Arm(n, ARMS_DIR / f"tal_{n}.py", main.mod)
    if "rec" in arms:
        assert {k for k, v in arms["rec"].mod.FLAGS.items() if v} == set(REC_FLAGS), "tal_rec.py FLAGS != rec"
    if variants:  # function variants run on assigners of the package module, as they would in training
        import ultralytics.utils.tal as pkg_tal
    for s in variants:
        n, p, fl = parse_arm_spec(s)
        arms[n] = Arm(n, p, pkg_tal, fl)
    routes = Arm("pr_routes", ARMS_DIR / "tal_pr_routes.py", main.mod) if with_routes else None
    return arms, routes


def route_copies(names, main_mod=None):
    """Route-logging copies (arms/tal_<arm>_routes.py, from make_route_tal.py) of the arms in `names` that have one:
    dict arm name -> Arm. Used untimed, only to label routes; e.g. pr -> tal_pr_routes.py, v3 -> tal_v3_routes.py."""
    out = {}
    for n in names:
        p = ARMS_DIR / f"tal_{n}_routes.py"
        if n != "main" and p.exists():
            out[n] = Arm(f"{n}_routes", p, main_mod)
    return out


def label_routes(arms, copies, state, args):
    """Route label of every arm for one call (run untimed, under the caller's autocast): the route-logging copy where
    one exists, else the arm's own TRACE/ROUTES, 'dense' for main and orig (pre-#27435) by construction.
    Returns (labels, first records)."""
    labels, recs = {}, {}
    for n, arm in arms.items():
        if n in DENSE_ARMS:
            labels[n] = "dense"
            continue
        a = copies.get(n, arm)
        a.drain_route()
        a(a.make(state), args)
        labels[n], r = a.drain_route()
        labels[n] = labels[n] or "?"
        recs[n] = r[0] if r else {}
    return labels, recs


def bind(*args, **kwargs):
    """Normalize a pair_overlaps(self, ...) call (positional or keyword) to (self, 9-tuple)."""
    self, rest = args[0], args[1:]
    d = dict(zip(PO_ARGS, rest))
    d.update(kwargs)
    return self, tuple(d[k] for k in PO_ARGS)


def same_bits(a, b):
    """True if dtype, shape and every bit (NaN payloads included) match."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


def mv(x, dev):
    return tuple(mv(i, dev) for i in x) if isinstance(x, (tuple, list)) else x.to(dev)


def sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(dev) == "mps":
        torch.mps.synchronize()


def load_cases(path, dev, n=None):
    """Captured calls (capture.py) moved to `dev`; gt masks restored to their captured dtype."""
    cap = torch.load(path, weights_only=False)
    out = []
    for i, c in enumerate(cap[:n] if n else cap):
        args = list(mv(tuple(c["args"]), dev))
        args[-1] = args[-1].to(getattr(torch, c.get("gt_dtype", "torch.bool").split(".")[-1]))
        out.append(dict(name=f"cap{i:03d}", state=c["state"], args=tuple(args), autocast=c["autocast"],
                        phase=c.get("phase", "train"), it=c.get("it")))
    return out


def autocast_ctx(dev, on):
    dt = "cuda" if str(dev).startswith("cuda") else str(dev)
    return torch.autocast(dt, enabled=bool(on))


# ---------------------------------------------------------------- nvidia-smi
def _num(s):
    try:
        return float(re.sub(r"[^\d.]", "", s))
    except ValueError:
        return None  # "N/A", "[Not Supported]" (unified-memory GPUs)


def smi_apps():
    """Compute processes on the GPU: list of (pid, name, used MiB or None). [] when nvidia-smi is missing."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    apps = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3 and p[0].isdigit():
            apps.append((int(p[0]), p[1].split("/")[-1], _num(p[2])))
    return apps


def smi_gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw,"
                              "clocks.sm", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    p = [x.strip() for x in out.strip().splitlines()[0].split(",")] if out.strip() else []
    keys = ("util_pct", "mem_used_mib", "temp_c", "power_w", "sm_mhz")
    return {k: _num(v) for k, v in zip(keys, p)}


def smi_snapshot():
    return dict(apps=[list(a) for a in smi_apps()], gpu=smi_gpu())


# ---------------------------------------------------------------- sanitizing
def sanitize_text(s):
    home = os.path.expanduser("~")
    if home and home != "/":
        s = s.replace(home, "<HOME>")
    return re.sub(r"/(home|Users)/[^/\s\"']+", "<HOME>", s)


def dump_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(sanitize_text(json.dumps(obj, indent=1, default=str)))
