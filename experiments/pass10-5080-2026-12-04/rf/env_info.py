"""Environment info as JSON. usage (via run.sh base): python env_info.py <out.json>"""

import json
import platform
import subprocess
import sys

import numpy
import torch
import ultralytics

q = lambda f: subprocess.run(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader"], capture_output=True,
                             text=True).stdout.strip()
smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
os_rel = dict(line.split("=", 1) for line in open("/etc/os-release").read().split("\n") if "=" in line)
info = dict(
    gpu=torch.cuda.get_device_name(0), compute_capability=".".join(map(str, torch.cuda.get_device_capability(0))),
    gpu_total_memory_gib=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
    driver=q("driver_version"), cuda_driver=smi.split("CUDA Version:")[1].split()[0] if "CUDA Version:" in smi else "",
    cuda_torch=torch.version.cuda, cudnn=torch.backends.cudnn.version(), torch=torch.__version__,
    ultralytics=ultralytics.__version__, python=platform.python_version(), numpy=numpy.__version__,
    os=os_rel.get("PRETTY_NAME", "").strip('"'), kernel=platform.release(), machine=platform.machine(),
    cpu_count=__import__("os").cpu_count(),
    ram_gib=round(int(open("/proc/meminfo").readline().split()[1]) / 2**20, 1),
    note="GPU shared with other users' jobs during all runs (see smi logs); unified CPU/GPU memory",
)
json.dump(info, open(sys.argv[1], "w"), indent=1)
print(json.dumps(info, indent=1))
