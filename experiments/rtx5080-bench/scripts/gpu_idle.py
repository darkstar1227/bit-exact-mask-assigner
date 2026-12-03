"""Check that the GPU is idle before timing. Never stops, kills or reconfigures anything; it only reads nvidia-smi.

Idle = no compute process other than this process tree, and utilization below --max_util (when reported).
Exit 0 if idle, or if ALLOW_BUSY=1 (then the status says shared=True, and every result file carries it).
Exit 3 if busy. --wait MIN polls every 30 s for up to MIN minutes before giving up.
usage: python gpu_idle.py [--wait 0] [--max_util 10] [--out status.json] [--tag NAME]
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

from common import dump_json, smi_apps, smi_gpu

ap = argparse.ArgumentParser()
ap.add_argument("--wait", type=float, default=float(os.environ.get("WAIT_IDLE_MIN", 0)))
ap.add_argument("--max_util", type=float, default=10)
ap.add_argument("--out", default="")
ap.add_argument("--tag", default="")
a = ap.parse_args()
allow = os.environ.get("ALLOW_BUSY", "0") == "1"


def own():
    """PIDs of this process and its ancestors (a harness parent holding a CUDA context is not 'another job')."""
    pids, p = {os.getpid()}, os.getppid()
    while p > 1:
        pids.add(p)
        try:
            p = int(open(f"/proc/{p}/stat").read().split(")")[-1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return pids


t_end = time.time() + 60 * a.wait
while True:
    apps = [x for x in smi_apps() if x[0] not in own()]
    gpu = smi_gpu()
    util = gpu.get("util_pct")
    busy = bool(apps) or (util is not None and util > a.max_util)
    if not busy or time.time() >= t_end:
        break
    print(f"[gpu_idle] busy ({len(apps)} other compute processes, util {util}); waiting...", flush=True)
    time.sleep(30)
st = dict(time=datetime.now().isoformat(timespec="seconds"), tag=a.tag, idle=not busy, shared=busy and allow,
          other_apps=[list(x) for x in apps], gpu=gpu, allow_busy=allow)
if a.out:
    dump_json(st, a.out)
print("GPU_IDLE" if not busy else ("GPU_SHARED (ALLOW_BUSY=1, results flagged)" if allow else "GPU_BUSY"),
      json.dumps(st), flush=True)
sys.exit(0 if (not busy or allow) else 3)
