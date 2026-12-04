#!/bin/bash
# Full rerun queue on the GPU host. usage: PY=<python> W=<workdir> setsid nohup ./queue.sh > logs/queue.log 2>&1 &
# W holds tree_base/, tree_fix/, deps/, polars_shim/, cfg/, yolo26n-seg.pt, pair_overlaps_patch.py and these scripts.
set -u
cd "$W"
export YOLO_PT=$W/yolo26n-seg.pt
R="./run.sh"; FIX=tree_fix/ultralytics/utils/tal.py; P=$W/pair_overlaps_patch.py
mkdir -p logs out dumps
smi() { echo "## $(date -Is) $1 | $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';') | $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)" >> logs/smi.log; }
tree() { case $1 in fix27435) echo fix;; *) echo base;; esac; }

# Task C (CPU): element counts for nc=1 / nc=2
CUDA_VISIBLE_DEVICES= $R base count_params.py out/count_params.json > logs/count_params.log 2>&1; tail -2 logs/count_params.log

# Task A: 100-iteration training, 640, AMP, batch 8/16/32, three arms, 3 reps with the arm order rotated
for rep in 1 2 3; do
  for b in 8 16 32; do
    case $rep in 1) arms="original fix27435 final";; 2) arms="final original fix27435";; 3) arms="fix27435 final original";; esac
    for arm in $arms; do
      tag=train_b${b}_${arm}_r$rep; smi "$tag"
      $R $(tree $arm) probe.py --mode run --arm $arm --iters 100 --batch $b --imgsz 640 --amp 1 --patch $P \
        --out out/$tag.json > logs/$tag.log 2>&1
      grep -h -E "RUN|Error|Traceback" logs/$tag.log | tail -2
    done
  done
done
echo "== TRAIN_DONE $(date -Is)"

# Task B: capture 6 real calls (3 iterations x one2many/one2one) per setting, then replay interleaved
for cfg in "224 8" "640 1" "320 8"; do
  set -- $cfg
  for amp in 1 0; do
    tag=small_${1}_b$2_amp$amp; smi "$tag"
    $R base probe.py --mode capture --arm original --iters 20 --batch $2 --imgsz $1 --amp $amp --dump_dir dumps/$tag \
      --dump_from 2 --dump_n 6 --out out/${tag}_capture.json > logs/${tag}_capture.log 2>&1
    grep -h -E "RUN|Error|Traceback" logs/${tag}_capture.log | tail -2
    $R base replay.py --dumps dumps/$tag --fix_tal $FIX --patch $P --out out/${tag}_replay.json --rounds 30 \
      > logs/${tag}_replay.log 2>&1
    grep -c "eq=True" logs/${tag}_replay.log; grep -h -E "Error|Traceback" logs/${tag}_replay.log | tail -2
  done
done
echo "== ALL_DONE $(date -Is)"
