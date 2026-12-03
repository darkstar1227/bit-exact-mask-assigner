"""torch.profiler (CPU + CUDA) on replayed real calls: where does each arm's per-call time go?

For every case and arm: one warm-up call, then one profiled call. Per call it reports
  syncs            cudaStreamSynchronize count (the sync study's "stream syncs": main 5, PR 14 AMP row-block /
                   6 FP32 dense, rec 5 on GB10), plus cudaEventSynchronize count; the harness's own drain after the
                   call (cudaDeviceSynchronize) is reported apart as tail_sync_ms
  sync_debug       number of synchronizing calls flagged by torch.cuda.set_sync_debug_mode('warn') (second count,
                   independent of the profiler), with the source line of each in the arm's file
  sync_wait_ms     host time blocked inside the call's sync calls and synchronous cudaMemcpy
  sync_ops_ms      host time of the ATen ops that read device values: item/_local_scalar_dense, nonzero, unique,
                   bincount, D2H copies (to/_to_copy/copy_ that end in a DtoH memcpy); outermost op only
  cpu_side_ms      profiled host time of the call minus sync_wait_ms (Python + ATen dispatch + launches)
  gpu_kernel_ms    summed device time of CUDA kernels; gpu_memcpy_ms, memset separately
  aten, launches   ATen op count, cudaLaunch* count; memcpy counts by kind (DtoH, HtoD pageable, ...)
  unclassified     CUDA runtime/driver API events not in the known set (name -> count), so nothing is dropped silently
Profiler overhead inflates host times; use the replay step for times, this step for the split and the counts.
A Chrome trace of the first case per arm is written next to OUT.
usage: python profile_calls.py --cap cap_amp1.pt --out profile_amp1.json [--ncases 16] [--arms main,pr,rec]
       [--variant name=path] ...
"""

import argparse
import collections
import linecache
import statistics as stx
import time
import warnings
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from common import autocast_ctx, dump_json, load_cases, route_copies, sanitize_text, std_arms

ap = argparse.ArgumentParser()
ap.add_argument("--cap", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--arms", default="main,pr,rec")
ap.add_argument("--variant", action="append", default=[])
ap.add_argument("--ncases", type=int, default=16)
ap.add_argument("--device", default="cuda")
ap.add_argument("--trace", type=int, default=1)
a = ap.parse_args()
dev = a.device
assert dev.startswith("cuda"), "profile step needs CUDA"
arms, R = std_arms(a.arms.split(","), a.variant)  # R: route-logging PR copy, used untimed for the PR label
RC = {"pr": R, **route_copies([n for n in arms if n != "pr"], arms["main"].mod)}  # + v3's copy when present
cases = load_cases(a.cap, dev, a.ncases or None)
SYNC_API = {"cudaStreamSynchronize", "cudaEventSynchronize", "cudaMemcpy"}  # inside the call
# cudaDeviceSynchronize = the harness's own drain after the call (torch.cuda.synchronize), reported apart as tail_sync
KNOWN_API = SYNC_API | {"cudaMemcpyAsync", "cudaMemsetAsync", "cudaEventRecord", "cudaEventQuery", "cudaStreamIsCapturing",
                        "cudaGetDevice", "cudaSetDevice", "cudaMalloc", "cudaFree", "cudaHostAlloc", "cudaFreeHost",
                        "cudaStreamWaitEvent", "cudaEventCreateWithFlags", "cudaEventDestroy", "cudaMemGetInfo",
                        "cudaPeekAtLastError", "cudaGetLastError", "cudaDeviceGetAttribute", "cudaPointerGetAttributes",
                        "cudaFuncGetAttributes", "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
                        "cudaStreamGetCaptureInfo", "cudaGetDeviceCount", "cudaFuncSetAttribute",
                        "cudaGetDeviceProperties", "cudaDeviceSynchronize", "cudaHostRegister", "cudaHostUnregister"}
SYNC_OPS = ("aten::item", "aten::_local_scalar_dense", "aten::nonzero", "aten::_unique2", "aten::unique_dim",
            "aten::unique_consecutive", "aten::bincount", "aten::to", "aten::_to_copy", "aten::copy_",
            "aten::repeat_interleave", "aten::masked_select")


def dur(e):
    return e.time_range.elapsed_us() / 1e3


def has_d2h(e):
    """True if a DtoH memcpy kernel was launched under this CPU op (copies that end on the host)."""
    stack = [e]
    while stack:
        x = stack.pop()
        for k in getattr(x, "kernels", []) or []:
            if "DtoH" in getattr(k, "name", ""):
                return True
        stack.extend(getattr(x, "cpu_children", []) or [])
    return False


def analyse(p, wall_ms):
    c, unk = collections.Counter(), collections.Counter()
    t = collections.defaultdict(float)
    for e in p.events():
        n, dt = e.name, str(e.device_type).split(".")[-1]
        if dt == "CUDA":
            if n.startswith("Memcpy"):
                c["memcpy_" + n.replace("Memcpy ", "").split(" (")[0] + ("_pageable" if "Pageable" in n else "")] += 1
                t["gpu_memcpy_ms"] += dur(e)
            elif n.startswith("Memset"):
                t["gpu_memset_ms"] += dur(e)
            else:
                c["kernels"] += 1
                t["gpu_kernel_ms"] += dur(e)
            continue
        if n.startswith("aten::"):
            c["aten"] += 1
            if n in SYNC_OPS:
                anc, q = False, e.cpu_parent
                while q is not None:
                    anc |= q.name in SYNC_OPS
                    q = q.cpu_parent
                if not anc and (n not in ("aten::to", "aten::_to_copy", "aten::copy_") or has_d2h(e)):
                    key = n.replace("aten::", "").replace("_local_scalar_dense", "item").lstrip("_")
                    t[f"op_{key}_ms"] += dur(e)
                    c[f"op_{key}"] += 1
                    t["sync_ops_ms"] += dur(e)
        elif n.startswith("cudaLaunch"):  # runtime launches (the sync study's "launches")
            c["launches"] += 1
        elif n.startswith("cuLaunch"):  # driver-API launches (e.g. JIT-compiled kernels), counted apart
            c["driver_launches"] += 1
        elif n.startswith("cuda") or (n.startswith("cu") and n[2:3].isupper()):  # runtime / driver API
            if n in SYNC_API:
                c[n] += 1
                t["sync_wait_ms"] += dur(e)
            elif n == "cudaDeviceSynchronize":
                c[n] += 1
                t["tail_sync_ms"] += dur(e)
            elif n not in KNOWN_API:
                unk[n] += 1
    r = dict(c, **t)
    r["syncs"] = c.get("cudaStreamSynchronize", 0)
    r["wall_profiled_ms"] = wall_ms
    r["cpu_side_ms"] = wall_ms - t.get("sync_wait_ms", 0.0)
    r["unclassified"] = dict(unk)
    return r


def sync_debug(arm, A, case):
    """Synchronizing calls flagged by torch's sync debug mode, with file:line of each."""
    torch.cuda.set_sync_debug_mode("warn")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with autocast_ctx(dev, case["autocast"]):
            arm(A, case["args"])
    torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    w = [x for x in w if "synchroniz" in str(x.message).lower()]
    sites = collections.Counter(f"{Path(x.filename).name}:{x.lineno}: {linecache.getline(x.filename, x.lineno).strip()[:100]}"
                                for x in w)
    return len(w), dict(sites)


out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
rows, per_arm = [], collections.defaultdict(lambda: collections.defaultdict(list))
for ci, c in enumerate(cases):
    row = dict(case=c["name"], autocast=c["autocast"], arms={})
    for n, arm in arms.items():
        A = arm.make(c["state"])
        with autocast_ctx(dev, c["autocast"]):
            arm(A, c["args"])  # warm-up
        torch.cuda.synchronize()
        arm.drain_route()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            t0 = time.perf_counter()
            with autocast_ctx(dev, c["autocast"]):
                arm(A, c["args"])
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
        label = arm.drain_route()[0]
        if n in RC:  # route-logging copy (pr, v3), untimed
            RC[n].drain_route()
            with autocast_ctx(dev, c["autocast"]):
                RC[n](RC[n].make(c["state"]), c["args"])
            label = RC[n].drain_route()[0]
        d = analyse(p, (t1 - t0) * 1e3)
        d["tail_ms"] = (t2 - t1) * 1e3
        d["route"] = label or ("dense" if n in ("main", "orig") else "")
        d["sync_debug"], d["sync_sites"] = sync_debug(arm, A, c)
        arm.drain_route()
        if a.trace and ci == 0:
            tp = out.with_name(f"{out.stem}_trace_{n}.json")
            p.export_chrome_trace(str(tp))
            tp.write_text(sanitize_text(tp.read_text()))
        row["arms"][n] = d
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                per_arm[n][k].append(v)
    rows.append(row)
    print(c["name"], " ".join(f"{n}: syncs {row['arms'][n]['syncs']} dbg {row['arms'][n]['sync_debug']} "
                              f"wait {row['arms'][n].get('sync_wait_ms', 0):.2f} cpu {row['arms'][n]['cpu_side_ms']:.2f} "
                              f"gpu {row['arms'][n].get('gpu_kernel_ms', 0):.2f} ms" for n in arms), flush=True)

keys = sorted({k for n in per_arm for k in per_arm[n]})
summ = {n: {k: stx.median(per_arm[n][k] + [0] * (len(rows) - len(per_arm[n][k]))) for k in keys} for n in arms}
for n in arms:
    summ[n]["routes"] = dict(collections.Counter(r["arms"][n]["route"] for r in rows))
    summ[n]["unclassified"] = dict(sum((collections.Counter(r["arms"][n]["unclassified"]) for r in rows),
                                       collections.Counter()))
    summ[n]["sync_sites_first_case"] = rows[0]["arms"][n]["sync_sites"] if rows else {}
dump_json(dict(meta=dict(cap=a.cap.split("/")[-1], ncases=len(rows), torch=torch.__version__,
                         gpu=torch.cuda.get_device_name(), arms={n: arms[n].sha256 for n in arms}),
               summary=summ, rows=rows), out)
print("PROFILE", {n: {k: round(summ[n].get(k, 0), 3) for k in ("syncs", "sync_debug", "sync_wait_ms", "cpu_side_ms",
                                                              "gpu_kernel_ms", "aten", "launches")} for n in arms})
