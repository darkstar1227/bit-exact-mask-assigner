#!/bin/bash
# Pass 10 (2026-12-04): every paper measurement of the final file on the RTX 5080, with the repository's own queues.
#   final = pair_overlaps_patch.py (eb84ad6c, port of PR head 5651bdbf2), prev = d0a500d3 (the file of the 2026-12-02 tables)
#   original = Ultralytics 8.4.220 (tree_base), #27435 = 8.4.220 + the one-line fix (tree_fix, tal.py = 8.4.226's)
# Stages: synthetic per-call (final, then prev), 100-iteration training + small-call replay, COCO per-call / speed /
# 3-epoch end to end, host-sync counts. The data lists (coco/lists) are built before this script (prep step).
# usage: PY=<python> ./master10.sh > logs/master10.log 2>&1   (from the bundle dir; the GPU must be idle)
set -u
B=$(cd "$(dirname "$0")" && pwd)
export PY
mkdir -p $B/logs $B/coco/logs $B/rf/logs
echo "== MASTER10_START $(date -Is) final $(sha256sum $B/pair_overlaps_patch.py | cut -c1-16) prev $(sha256sum $B/pair_overlaps_patch_prev.py | cut -c1-16)"
own="probe.py|replay.py|bench.py|percall.py|e2e_train.py|sync_counts.py|count_params.py|env_info.py"
foreign() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read p; do
  [ -z "$p" ] && continue
  ps -o args= -p $p 2>/dev/null | grep -q -E "$own" && [ "$(ps -o user= -p $p)" = "$USER" ] && continue; echo -n "$p "; done; }
gate() {  # before each stage: no foreign compute process (wait up to 10 min, then record and continue)
  for i in $(seq 60); do f=$(foreign); [ -z "$f" ] && { echo "## $(date -Is) $1: GPU idle"; return; }
    [ $i = 1 ] && echo "## $(date -Is) $1: waiting, foreign GPU pids: $f"; sleep 10; done
  echo "## $(date -Is) $1: STILL BUSY after 10 min: $(foreign)"; }
touch $B/logs/master10.running
( while [ -e $B/logs/master10.running ] && kill -0 $$ 2>/dev/null; do
    echo "$(date +%H:%M:%S) foreign=[$(foreign)] $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"; sleep 10
  done ) > $B/logs/gpu_10s.log 2>&1 &
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
(cd $B/coco && ./run.sh base env_info.py $B/logs/env_base.json > $B/logs/env_base.log 2>&1; ./run.sh fix env_info.py $B/logs/env_fix.json > $B/logs/env_fix.log 2>&1)

gate syn
cd $B/coco && W=$B/coco ./syn/queue.sh > logs/syn.log 2>&1; echo "syn rc=$?"
sed -e 's/P=pair_overlaps_patch.py; O=syn;/P=pair_overlaps_patch_prev.py; O=syn_prev;/' syn/queue.sh > syn/queue_prev.sh
chmod +x syn/queue_prev.sh; W=$B/coco ./syn/queue_prev.sh > logs/syn_prev.log 2>&1; echo "syn_prev rc=$?"
echo "== SYN_ALL_DONE $(date -Is)"

gate rf
cd $B/rf && mkdir -p logs && W=$B/rf ./queue.sh > logs/queue.log 2>&1; echo "rf rc=$?"
echo "== RF_ALL_DONE $(date -Is)"

gate coco
cd $B/coco && W=$B/coco ./queue.sh > logs/queue.log 2>&1; echo "coco rc=$?"
echo "== COCO_ALL_DONE $(date -Is)"

gate sync
cd $B/coco && D=$(ls -d pc/pc_*/dumps | paste -sd,) && ./run.sh base sync_counts.py \
  --fix_tal tree_fix/ultralytics/utils/tal.py --patch pair_overlaps_patch.py --prev pair_overlaps_patch_prev.py \
  --out sync_counts.json --dumps "$D" \
  --synth small:640:8:1,mixed:640:8:1,large:640:8:1,medium:640:8:1,huge:640:8:1,small:1280:4:1,mixed:1280:4:1,small:640:8:0,mixed:640:8:0,large:640:8:0,huge:640:8:0,small:1280:4:0 \
  > logs/sync_counts.log 2>&1; echo "sync rc=$?"; grep SUMMARY logs/sync_counts.log | cut -c1-300
rm -f $B/logs/master10.running
echo "== MASTER10_DONE $(date -Is)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
