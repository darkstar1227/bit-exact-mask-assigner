#!/bin/bash
# Full 5080 plan for PR #27495, run on the target from the unpacked bundle. Uses an existing python (PY) with torch;
# ultralytics comes from the bundle trees via PYTHONPATH (nothing is installed, no network needed).
#
# usage: PY=<python> ./scripts/run_all.sh
#   env knobs (defaults): REPEATS=3 EPOCHS=5 ROUNDS=30 NCAP=32 NPROF=16 WORKERS=4 WARMUP_IT=10
#     STEPS="env data capture routes replay profile train"   VARIANTS="name=/path/file.py[:flags] ..."
#     ARMS=main,pr,rec (replay/profile/synth; pass 2 adds v3: ARMS=main,pr,rec,v3)
#     synth step (pass 2, not in the default STEPS): SYNTH_CASES="kind,imgsz,batch;..." (default: synth_percall.py's)
#       SYNTH_ROUNDS=$ROUNDS SYNTH_WARMUP=3 SYNTH_CAP_S=60 (per workload and AMP setting)
#     pass 2: STEPS="env data capture routes replay profile synth" ARMS=main,pr,rec,v3
#     TRAIN_ARMS=<arms for train_ab> (default: train_ab.py's main,pr,rec)
#     pass 3: STEPS="env data capture routes replay profile synth train" ARMS=main,orig,pr,rec,v3 TRAIN_ARMS=orig,main,v3
#     QUICK=1 (dry-run sizes)  ALLOW_BUSY=1 (run on a shared GPU, results flagged)  WAIT_IDLE_MIN=0
#     OUT=<results dir> (default results/<timestamp>)  WORK=<scratch dir> (default work/)  KEEP_CAP=0
#     DEVICE=0  FRACTION=1.0
#     dataset knobs (defaults = today's coco128-seg run): DATA=<dataset yaml> (default $WORK/data/coco128-seg.yaml; when set,
#       the 'data' step is skipped), WEIGHTS=<.pt> (default $WORK/yolo26n-seg.pt), IMGSZ=640, BATCH=8
#       (SpaceNet 7 variants: see SETTINGS.md section 'SpaceNet 7')
set -u
B=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:?set PY to the python interpreter of the torch venv}
if [ "${QUICK:-0}" = 1 ]; then
  : "${REPEATS:=1}" "${EPOCHS:=1}" "${ROUNDS:=3}" "${NCAP:=8}" "${NPROF:=2}" "${WARMUP_IT:=3}" "${CAP_EPOCHS:=1}"
  : "${SYNTH_CASES:=small,640,2;few,640,2;huge,640,2}" "${SYNTH_WARMUP:=1}" "${SYNTH_CAP_S:=20}"
fi
REPEATS=${REPEATS:-3}; EPOCHS=${EPOCHS:-5}; ROUNDS=${ROUNDS:-30}; NCAP=${NCAP:-32}; NPROF=${NPROF:-16}
WORKERS=${WORKERS:-4}; WARMUP_IT=${WARMUP_IT:-10}; CAP_EPOCHS=${CAP_EPOCHS:-4}; DEVICE=${DEVICE:-0}
FRACTION=${FRACTION:-1.0}
ARMS=${ARMS:-main,pr,rec}; SYNTH_ROUNDS=${SYNTH_ROUNDS:-$ROUNDS}; SYNTH_WARMUP=${SYNTH_WARMUP:-3}; SYNTH_CAP_S=${SYNTH_CAP_S:-60}
case $DEVICE in cpu|mps) TDEV=$DEVICE;; *) TDEV=cuda;; esac  # device of the per-call steps (capture takes DEVICE)
STEPS=${STEPS:-"env data capture routes replay profile train"}
OUT=${OUT:-$B/results/$(date +%Y%m%d-%H%M%S)}; W=${WORK:-$B/work}
mkdir -p "$OUT/logs" "$W/cfg/mpl" "$W/cap"
export PYTHONPATH=$B/trees/main:$B/scripts YOLO_CONFIG_DIR=$W/cfg MPLCONFIGDIR=$W/cfg/mpl YOLO_OFFLINE=1 \
  YOLO_AUTOINSTALL=0 PYTHONDONTWRITEBYTECODE=1 TORCH_DISABLE_NATIVE_JIT=${TORCH_DISABLE_NATIVE_JIT:-1}
"$PY" -c "import polars" 2>/dev/null || export PYTHONPATH=$PYTHONPATH:$B/shims  # harness-only polars stand-in
VARG=(); for v in ${VARIANTS:-}; do VARG+=(--variant "$v"); done
DATA_GIVEN=${DATA:+1}; IMGSZ=${IMGSZ:-640}; BATCH=${BATCH:-8}
DATA=${DATA:-$W/data/coco128-seg.yaml}; WEIGHTS=${WEIGHTS:-$W/yolo26n-seg.pt}
[ "$WEIGHTS" = "$W/yolo26n-seg.pt" ] && { cp -n "$B/assets/yolo26n-seg.pt" "$WEIGHTS" 2>/dev/null || true; }
printf '{"data": "%s", "weights": "%s", "imgsz": %s, "batch": %s}\n' "$DATA" "$WEIGHTS" "$IMGSZ" "$BATCH" > "$OUT/run_config.json"
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
log() { echo "== $* $(date -Is)" | tee -a "$OUT/run_all.log"; }
r() {  # r NAME cmd...   (stdout+stderr to logs/NAME.log, last result line echoed)
  local n=$1; shift; log "$n"
  "$@" > "$OUT/logs/$n.log" 2>&1; local rc=$?
  echo "   rc=$rc $(grep -E '^(GPU_|ROUTE_CHECK|REPLAY|PROFILE|SYNTH|CAPTURED|DATA|TRAIN_AB_DONE|STRIP)' "$OUT/logs/$n.log" | tail -1 | cut -c1-400)" | tee -a "$OUT/run_all.log"
  [ $rc = 0 ] || echo "$n rc=$rc" >> "$OUT/FAILED"
  return $rc
}
idle() { r "idle_$1" "$PY" "$B/scripts/gpu_idle.py" --out "$OUT/logs/idle_$1.json" --tag "$1" || { log "ABORT: GPU busy before $1 (nothing was stopped; rerun later or ALLOW_BUSY=1)"; exit 3; }; }

log "START data=$DATA weights=$WEIGHTS imgsz=$IMGSZ batch=$BATCH"
log "START bundle $(cd "$B" && sha256sum MANIFEST.json | cut -c1-16) steps: $STEPS"
cp "$B/MANIFEST.json" "$OUT/"
idle start
has env && r env_info "$PY" "$B/scripts/env_info.py" "$OUT/env.json"
has data && [ -z "$DATA_GIVEN" ] && { r data "$PY" "$B/scripts/prep_data.py" "$W" coco128 || exit 1; }
if has capture; then
  for amp in 1 0; do
    idle "capture_amp$amp"
    (cd "$W" && r "capture_amp$amp" "$PY" "$B/scripts/capture.py" --data "$DATA" --weights "$WEIGHTS" --amp $amp \
      --out "$W/cap/cap_amp$amp.pt" --max_calls "$NCAP" --epochs "$CAP_EPOCHS" --workers "$WORKERS" --imgsz "$IMGSZ" --batch "$BATCH" \
      --device "$DEVICE" --project "$W/runs_capture" --fraction "$FRACTION") || exit 1
  done
fi
has routes && r route_check "$PY" "$B/scripts/check_route_tal.py" "$OUT/route_check.json" --cap "$W/cap/cap_amp1.pt" \
  --cap "$W/cap/cap_amp0.pt" --device "$TDEV"
if has replay; then
  for amp in 1 0; do
    idle "replay_amp$amp"
    r "replay_amp$amp" "$PY" "$B/scripts/percall_replay.py" --cap "$W/cap/cap_amp$amp.pt" \
      --out "$OUT/replay_amp$amp.json" --rounds "$ROUNDS" --arms "$ARMS" --device "$TDEV" "${VARG[@]}"
  done
fi
if has profile; then
  for amp in 1 0; do
    idle "profile_amp$amp"
    r "profile_amp$amp" "$PY" "$B/scripts/profile_calls.py" --cap "$W/cap/cap_amp$amp.pt" \
      --out "$OUT/profile/profile_amp$amp.json" --ncases "$NPROF" --arms "$ARMS" "${VARG[@]}"
  done
fi
if has synth; then  # synthetic inputs only; no capture needed
  SC=(); [ -n "${SYNTH_CASES:-}" ] && SC=(--cases "$SYNTH_CASES")
  for amp in 1 0; do
    idle "synth_amp$amp"
    r "synth_amp$amp" "$PY" "$B/scripts/synth_percall.py" --out "$OUT/synth_amp$amp.json" --amp $amp --arms "$ARMS" \
      --rounds "$SYNTH_ROUNDS" --warmup "$SYNTH_WARMUP" --case_cap_s "$SYNTH_CAP_S" --device "$TDEV" "${SC[@]}"
  done
fi
if has train; then
  TA=(); [ -n "${TRAIN_ARMS:-}" ] && TA=(--arms "$TRAIN_ARMS")
  (cd "$W" && r train_ab "$PY" "$B/scripts/train_ab.py" --data "$DATA" --weights "$WEIGHTS" --out "$OUT/train_ab" \
    --repeats "$REPEATS" --epochs "$EPOCHS" --workers "$WORKERS" --warmup_it "$WARMUP_IT" --device "$DEVICE" \
    --imgsz "$IMGSZ" --batch "$BATCH" \
    --fraction "$FRACTION" "${TA[@]}" "${VARG[@]}")
fi
r summarize "$PY" "$B/scripts/summarize.py" "$OUT"
[ "${KEEP_CAP:-0}" = 1 ] || rm -rf "$W/cap" "$W/runs_capture"
log "DONE results in $OUT (tables: $OUT/tables.md); failed steps: $( [ -f "$OUT/FAILED" ] && tr '\n' ' ' < "$OUT/FAILED" || echo none)"
"$PY" "$B/scripts/sanitize.py" "$OUT" | tee -a "$OUT/run_all.log"  # last, so the DONE line is sanitized too
