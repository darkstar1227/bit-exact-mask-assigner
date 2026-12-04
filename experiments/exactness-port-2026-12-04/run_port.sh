#!/bin/bash
# Exactness of the ported final file (2026-12-04) against Ultralytics 8.4.226 tal.py: suites + non-bool mask check.
set -u
cd "$(dirname "$0")"
PATCH=../../code/pair_overlaps_patch.py
export PYTHONPATH=${TREE:?set TREE}${EXTRA_PATH:+:$EXTRA_PATH} PYTHONDONTWRITEBYTECODE=1 YOLO_OFFLINE=1
O=results_port/raw; mkdir -p "$O"
r() { local n=$1; shift; echo "== $n $(date -Is)"; "$@" > "$O/$n.log" 2>&1; echo "   rc=$? $(grep SUMMARY "$O/$n.log" | cut -c1-300)"; }
echo "== PORT_START $(date -Is) patch $(sha256sum $PATCH | cut -c1-16)"
r suite_cpu "$PY" scripts/suite.py cpu "$PATCH" "$O/suite_cpu.json"
r nonbinary_cpu "$PY" scripts/nonbinary_check.py cpu "$PATCH" control/pair_overlaps_patch.py "$O/nonbinary_cpu.json"
export TORCH_DISABLE_NATIVE_JIT=1
r suite_cuda "$PY" scripts/suite.py cuda "$PATCH" "$O/suite_cuda.json"
FLAT=1 r suite_flat "$PY" scripts/suite.py cuda "$PATCH" "$O/suite_flat.json"
r nonbinary_cuda "$PY" scripts/nonbinary_check.py cuda "$PATCH" control/pair_overlaps_patch.py "$O/nonbinary_cuda.json"
echo "== PORT_DONE $(date -Is)"
