#!/bin/bash
# Per-call exactness experiments on synthetic inputs. Run from this directory on a CUDA host:
#   PY=<python> TREE=<dir holding the ultralytics package (8.4.220-8.4.222 tal.py)> ./run.sh
# Outputs results/raw/*.json and results/raw/*.log. CUDA runs set TORCH_DISABLE_NATIVE_JIT=1 for both arms, because
# the test host lacks Python headers for a natively compiled PyTorch kernel; both arms run under the same setting.
set -u
cd "$(dirname "$0")"
PATCH=${PATCH:-../../code/pair_overlaps_patch.py}
export PYTHONPATH=${TREE:?set TREE}${EXTRA_PATH:+:$EXTRA_PATH} PYTHONDONTWRITEBYTECODE=1 YOLO_OFFLINE=1
O=results/raw; mkdir -p "$O"
r() { local n=$1; shift; echo "== $n $(date -Is)"; "$@" > "$O/$n.log" 2>&1; echo "   rc=$? $(grep SUMMARY "$O/$n.log" | cut -c1-300)"; }
r suite_cpu "$PY" scripts/suite.py cpu "$PATCH" "$O/suite_cpu.json"
r cancel_cpu "$PY" scripts/cancel_check.py cpu "$PATCH" historical/r5_tal.diff "$O/cancel_cpu.json"
r gemm_cpu "$PY" scripts/gemm_probe.py cpu "$O/gemm_cpu.json"
export TORCH_DISABLE_NATIVE_JIT=1
r suite_cuda "$PY" scripts/suite.py cuda "$PATCH" "$O/suite_cuda.json"
FLAT=1 r suite_flat "$PY" scripts/suite.py cuda "$PATCH" "$O/suite_flat.json"
r cancel_cuda "$PY" scripts/cancel_check.py cuda "$PATCH" historical/r5_tal.diff "$O/cancel_cuda.json"
r gemm_cuda "$PY" scripts/gemm_probe.py cuda "$O/gemm_cuda.json"
echo "== EXACTNESS_DONE $(date -Is)"
