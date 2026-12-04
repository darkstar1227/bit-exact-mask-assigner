#!/bin/bash
# Ported file vs Ultralytics 8.4.220 tal.py (the paper reference): run.sh (suites, cancellation, GEMM probe) + edge tests.
set -u
cd "$(dirname "$0")"
echo "== BASE_START $(date -Is) patch $(sha256sum ../../code/pair_overlaps_patch.py | cut -c1-16)"
./run.sh
export PYTHONPATH=$TREE${EXTRA_PATH:+:$EXTRA_PATH} PYTHONDONTWRITEBYTECODE=1 YOLO_OFFLINE=1
"$PY" ../../code/tests/test_edges.py > results/raw/edges_cpu.log 2>&1; echo "edges_cpu rc=$? $(tail -n 1 results/raw/edges_cpu.log)"
TORCH_DISABLE_NATIVE_JIT=1 "$PY" ../../code/tests/test_edges.py --device cuda > results/raw/edges_cuda.log 2>&1; echo "edges_cuda rc=$? $(tail -n 1 results/raw/edges_cuda.log)"
echo "== BASE_DONE $(date -Is)"
