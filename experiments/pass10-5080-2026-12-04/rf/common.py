"""Shared helpers: load the #27435 tal.py and the patch side by side, compare bits, probe the patch route."""

import importlib.util
import os
import subprocess

import torch


def load_fix(tal_path):
    """Load the #27435 tal.py as ultralytics.utils.tal_fix (relative imports resolve in the installed package)."""
    spec = importlib.util.spec_from_file_location("ultralytics.utils.tal_fix", tal_path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_patch(path):
    """Load the patch module without enabling it."""
    os.environ["PAIR_OVERLAPS_PATCH"] = "0"
    spec = importlib.util.spec_from_file_location("pair_overlaps_patch", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def as_cls(obj, cls):
    """Shallow copy of an assigner as an instance of `cls` (same attributes), so `super()` works in that module."""
    new = cls.__new__(cls)
    new.__dict__.update(obj.__dict__)
    return new


def same_bits(a, b):
    """True if dtype, shape and every bit (NaN payloads included) match."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def probe_route(pn, fn):
    """Run fn() while counting the patch's route markers; returns (result, route label, counters).

    Window marker: the module's _window_offsets (files from 2026-12-04, device-planned runs) or torch.repeat_interleave
    (earlier files). bits_min: the smallest _index_bits value the call used (None if it never queried the tier).
    """
    c = {"crop": 0, "bmm": 0, "rep": 0, "bits_min": None}
    crop, bmm, rep = pn.crop_mask, torch.bmm, torch.repeat_interleave
    wo, ib = getattr(pn, "_window_offsets", None), getattr(pn, "_index_bits", None)

    def w(key, f):
        def g(*a, **k):
            c[key] += 1
            return f(*a, **k)

        return g

    def bits(*a, **k):
        b = ib(*a, **k)
        c["bits_min"] = b if c["bits_min"] is None else min(c["bits_min"], b)
        return b

    pn.crop_mask, torch.bmm = w("crop", crop), w("bmm", bmm)
    if wo is not None:
        pn._window_offsets = w("rep", wo)
    else:
        torch.repeat_interleave = w("rep", rep)
    if ib is not None:
        pn._index_bits = bits
    try:
        out = fn()
    finally:
        pn.crop_mask, torch.bmm, torch.repeat_interleave = crop, bmm, rep
        if wo is not None:
            pn._window_offsets = wo
        if ib is not None:
            pn._index_bits = ib
    if c["rep"]:
        route = "window"
    elif c["bmm"] and c["crop"]:
        route = "dense-mixed"
    elif c["bmm"]:
        route = "dense-rowblock"
    elif c["crop"]:
        route = "dense-plain"
    else:
        route = "no-mask-pairs"
    return out, route, c


def smi():
    """Other GPU users at this moment: compute apps and utilization (for the logs)."""
    q = lambda a: subprocess.run(["nvidia-smi", *a, "--format=csv,noheader"], capture_output=True, text=True).stdout
    return {
        "apps": q(["--query-compute-apps=pid,used_memory"]).strip().replace("\n", "; "),
        "gpu": q(["--query-gpu=utilization.gpu,temperature.gpu,power.draw"]).strip(),
    }
