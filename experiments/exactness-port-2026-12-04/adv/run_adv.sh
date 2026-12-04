#!/bin/bash
# Adversarial bit check of the ported patch file vs main (8.4.226 tal.py), forced routes / tiers / int64. Runs after run_base.sh.
set -u
cd "$(dirname "$0")"
B=$HOME/emia-port-2026-12-04
# (base run already done)
export PYTHONPATH=$B/tree_226:$B/polars_shim PYTHONDONTWRITEBYTECODE=1 YOLO_OFFLINE=1 TORCH_DISABLE_NATIVE_JIT=1
echo "== ADV_START $(date -Is) patch $(sha256sum $B/code/pair_overlaps_patch.py | cut -c1-16)"
$VENV/bin/python adv_bits.py adv_bits_patch_gb10.json --heads "" --patch $B/code/pair_overlaps_patch.py > adv_bits_patch_gb10.log 2>&1
echo "rc=$? $(grep "^ADV" adv_bits_patch_gb10.log)"
echo "== ADV_DONE $(date -Is)"
