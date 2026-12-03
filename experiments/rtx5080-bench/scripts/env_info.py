"""Environment info as JSON (adapted from experiments/coco/scripts/env_info.py; tolerant of missing fields).
usage: (PYTHONPATH=<bundle>/trees/main) python env_info.py OUT.json"""

import json
import os
import platform
import subprocess
import sys

import numpy
import torch
import ultralytics

from common import dump_json, manifest, smi_snapshot


def q(f):
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def read(p, default=""):
    try:
        return open(p).read()
    except OSError:
        return default


smi = ""
try:
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=20).stdout
except (OSError, subprocess.TimeoutExpired):
    pass
os_rel = dict(x.split("=", 1) for x in read("/etc/os-release").splitlines() if "=" in x)
cuda = torch.cuda.is_available()
mem = read("/proc/meminfo").split("\n")[0].split()
info = dict(
    gpu=torch.cuda.get_device_name(0) if cuda else "none",
    compute_capability=".".join(map(str, torch.cuda.get_device_capability(0))) if cuda else "",
    gpu_total_memory_gib=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if cuda else None,
    driver=q("driver_version"), cuda_driver=smi.split("CUDA Version:")[1].split()[0] if "CUDA Version:" in smi else "",
    gpu_clocks_max=q("clocks.max.sm,clocks.max.mem"), power_limit=q("power.limit"), pstate=q("pstate"),
    cuda_torch=torch.version.cuda, cudnn=torch.backends.cudnn.version() if cuda else None, torch=torch.__version__,
    ultralytics=ultralytics.__version__, python=platform.python_version(), numpy=numpy.__version__,
    os=os_rel.get("PRETTY_NAME", platform.platform()).strip('"'), kernel=platform.release(), machine=platform.machine(),
    cpu=(next((x.split(":", 1)[1].strip() for x in read("/proc/cpuinfo").splitlines() if x.startswith("model name")),
              platform.processor())), cpu_count=os.cpu_count(),
    ram_gib=round(int(mem[1]) / 2**20, 1) if len(mem) > 1 else None,
    env={k: os.environ.get(k) for k in ("TORCH_DISABLE_NATIVE_JIT", "CUBLAS_WORKSPACE_CONFIG", "ALLOW_BUSY",
                                        "CUDA_VISIBLE_DEVICES", "YOLO_OFFLINE", "YOLO_AUTOINSTALL")},
    smi=smi_snapshot() if cuda else {}, bundle=manifest().get("commits", {}), executable=sys.executable,
)
dump_json(info, sys.argv[1])
print(json.dumps({k: v for k, v in info.items() if k != "smi"}, indent=1, default=str))
