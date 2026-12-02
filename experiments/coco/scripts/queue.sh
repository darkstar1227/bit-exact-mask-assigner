#!/bin/bash
# Full experiment queue on the GPU host. usage: PY=<python> W=<workdir> setsid nohup ./queue.sh > logs/queue.log 2>&1 &
set -u
cd "$W"
R="./run.sh"; FIX=tree_fix/ultralytics/utils/tal.py; P=pair_overlaps_patch.py
echo "== START $(date -Is) patch sha256 $(sha256sum "$P" | cut -c1-16)"
smi() { echo "## $(date -Is) $1 | $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';') | $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)" >> logs/smi.log; }

# 1) per-call equality on every call + dumps, then replay timing of the dumps
for cfg in "n 640 8 1" "n 640 8 0" "n 640 16 1" "n 640 16 0" "n 1280 8 1" "n 1280 8 0" "n 1280 16 1" \
           "s 640 8 1" "s 640 8 0" "s 640 16 1" "s 640 16 0" "m 640 8 1" "m 640 8 0" "m 640 16 1" "m 640 16 0" "m 1280 8 1"; do
  set -- $cfg; tag=pc_$1_$2_b$3_amp$4
  smi "$tag start"
  $R base percall.py --model yolo26$1-seg.pt --data lists/percall.yaml --imgsz $2 --batch $3 --amp $4 --fix_tal $FIX \
    --patch $P --out pc/$tag --dump_n 6 > logs/$tag.log 2>&1
  grep -h PERCALL logs/$tag.log | tail -1 | cut -c1-400
  $R base replay.py --dumps pc/$tag/dumps --fix_tal $FIX --patch $P --out pc/$tag/replay.json --rounds 20 \
    > logs/${tag}_replay.log 2>&1
  grep -c eq=True logs/${tag}_replay.log
  smi "$tag end"
done
echo "== PERCALL_DONE $(date -Is)"

# 2) short speed runs: 1 epoch on the 256-image list, arms rotated, 3 repeats
for cfg in "n 8" "n 16" "s 8" "m 8"; do
  set -- $cfg
  for rep in 1 2 3; do
    case $rep in 1) arms="base fix patch";; 2) arms="fix patch base";; 3) arms="patch base fix";; esac
    for arm in $arms; do
      tree=base; [ $arm = fix ] && tree=fix
      tag=speed_$1_b$2_${arm}_r$rep; smi "$tag"
      $R $tree e2e_train.py --arm $arm --model yolo26$1-seg.pt --data lists/percall.yaml --project $W/speed --name $tag \
        --epochs 1 --batch $2 --close_mosaic 0 --patch $P > logs/$tag.log 2>&1
      grep -h FINAL logs/$tag.log | cut -c1-300
    done
  done
done
echo "== SPEED_DONE $(date -Is)"

# 3) end-to-end equality: 4000 train / 1000 val images, 3 epochs (mosaic closed in the last), yolo26n-seg, AMP
for arm in base patch fix baserep; do
  tree=base; [ $arm = fix ] && tree=fix; a=$arm; [ $arm = baserep ] && a=base
  smi "e2e_${arm}_ov1"
  $R $tree e2e_train.py --arm $a --model yolo26n-seg.pt --data lists/e2e.yaml --project $W/e2e --name ${arm}_ov1 \
    --epochs 3 --close_mosaic 1 --overlap 1 --patch $P > logs/e2e_${arm}_ov1.log 2>&1
  grep -h FINAL logs/e2e_${arm}_ov1.log | cut -c1-300
done
for arm in base patch; do
  smi "e2e_${arm}_ov0"
  $R base e2e_train.py --arm $arm --model yolo26n-seg.pt --data lists/e2e.yaml --project $W/e2e --name ${arm}_ov0 \
    --epochs 3 --close_mosaic 1 --overlap 0 --patch $P > logs/e2e_${arm}_ov0.log 2>&1
  grep -h FINAL logs/e2e_${arm}_ov0.log | cut -c1-300
done
echo "== ALL_DONE $(date -Is)"
