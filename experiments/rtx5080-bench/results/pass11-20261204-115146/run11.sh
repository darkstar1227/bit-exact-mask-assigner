#!/bin/bash
# Pass 11 (2026-12-04): pass 9 rerun (same trees, arms, data, weights, settings) with peak_in_training.py logging the
# image file names of each call batch, so the peak call can be matched across machines. FP32 then AMP, 1 epoch each.
cd "$(dirname "$0")"; B=$PWD
PY=${PY:?set PY to the python interpreter of the torch venv}; OUT=$B/results/pass11-$(date +%Y%m%d-%H%M%S); W=$B/work
mkdir -p "$OUT/logs" "$B/runs"
export PYTHONPATH=$B/trees/main:$B/scripts YOLO_CONFIG_DIR=$W/cfg MPLCONFIGDIR=$W/cfg/mpl YOLO_OFFLINE=1 YOLO_AUTOINSTALL=0 PYTHONDONTWRITEBYTECODE=1 TORCH_DISABLE_NATIVE_JIT=1
"$PY" -c "import polars" 2>/dev/null || export PYTHONPATH=$PYTHONPATH:$B/shims
echo "PASS11_START $(date -u +%FT%TZ) script $(sha256sum scripts/peak_in_training.py | cut -c1-16)" > pass11.status
# pass 11 runs in a copy of the pass 9 bundle (arms, trees, shims, work linked)
cp ../pass9/bench5080/MANIFEST.json "$OUT/"
"$PY" scripts/env_info.py "$OUT/env.json" > "$OUT/logs/env_info.log" 2>&1
for amp in 0 1; do
  "$PY" scripts/gpu_idle.py --out "$OUT/logs/idle_amp$amp.json" --tag "peak_amp$amp" || { echo "ABORT busy amp$amp" >> pass11.status; break; }
  (cd "$B/runs" && "$PY" "$B/scripts/peak_in_training.py" --data "$W/data/coco128-seg.yaml" --weights "$W/yolo26n-seg.pt" --amp $amp --arms main,v3 --out "$OUT/peak_amp$amp.json" --project "$B/runs/runs_peak") > "$OUT/logs/peak_amp$amp.log" 2>&1
  echo "amp$amp rc=$? $(date -u +%FT%TZ)" >> pass11.status
done
"$PY" scripts/sanitize.py "$OUT" > /dev/null 2>&1
echo "PASS11_DONE $(date -u +%FT%TZ)" >> pass11.status
