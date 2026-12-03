#!/bin/bash
# Optional long arm: full COCO train2017 short comparison, main vs PR (same seed), AMP on and off, 1 epoch by default.
# Needs an Ultralytics-layout COCO with segment labels at COCO_ROOT (images/{train2017,val2017},
# labels/{train2017,val2017}, train2017.txt, val2017.txt). COCO_DOWNLOAD=1 fetches it into COCO_ROOT with the main
# tree's own coco.yaml script (needs internet: labels-segments zip + train2017.zip 19 GB + val2017.zip 1 GB).
#
# usage: PY=<python> COCO_ROOT=<dir> ./scripts/run_long.sh
#   env: EPOCHS=1 ARMS=main,pr AMPS=1,0 REPEATS=1 WORKERS=8 BATCH=8 DEVICE=0 OUT=results/long-<ts> ALLOW_BUSY=0
set -u
B=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:?set PY}; : "${COCO_ROOT:?set COCO_ROOT}"
OUT=${OUT:-$B/results/long-$(date +%Y%m%d-%H%M%S)}; W=${WORK:-$B/work}
mkdir -p "$OUT/logs" "$W/cfg/mpl"
export PYTHONPATH=$B/trees/main:$B/scripts YOLO_CONFIG_DIR=$W/cfg MPLCONFIGDIR=$W/cfg/mpl YOLO_AUTOINSTALL=0 \
  PYTHONDONTWRITEBYTECODE=1 TORCH_DISABLE_NATIVE_JIT=${TORCH_DISABLE_NATIVE_JIT:-1}
[ "${COCO_DOWNLOAD:-0}" = 1 ] || export YOLO_OFFLINE=1
"$PY" -c "import polars" 2>/dev/null || export PYTHONPATH=$PYTHONPATH:$B/shims  # harness-only polars stand-in
cp -n "$B/assets/yolo26n-seg.pt" "$W/yolo26n-seg.pt" 2>/dev/null || true
cp "$B/MANIFEST.json" "$OUT/"
DL=(); [ "${COCO_DOWNLOAD:-0}" = 1 ] && DL=(--coco_download)
"$PY" "$B/scripts/prep_data.py" "$W" coco --coco_root "$COCO_ROOT" "${DL[@]}" 2>&1 | tee "$OUT/logs/prep_coco.log" | tail -3
"$PY" "$B/scripts/env_info.py" "$OUT/env.json" > "$OUT/logs/env_info.log" 2>&1
(cd "$W" && "$PY" "$B/scripts/train_ab.py" --data "$W/data/coco-seg.yaml" --weights "$W/yolo26n-seg.pt" \
  --out "$OUT/train_ab" --arms "${ARMS:-main,pr}" --amp "${AMPS:-1,0}" --repeats "${REPEATS:-1}" \
  --epochs "${EPOCHS:-1}" --labels 0 --workers "${WORKERS:-8}" --batch "${BATCH:-8}" --device "${DEVICE:-0}" \
  --warmup_it 50 --resolve_every 500) 2>&1 | tee "$OUT/logs/train_ab.log"
"$PY" "$B/scripts/summarize.py" "$OUT"
"$PY" "$B/scripts/sanitize.py" "$OUT"
echo "LONG_DONE $OUT"
