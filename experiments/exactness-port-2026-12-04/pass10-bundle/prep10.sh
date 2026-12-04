#!/bin/bash
# Before the GPU window (CPU only): weights from the verified download, COCO lists (first 4000 / last 1000 of val2017).
set -u
B=$(cd "$(dirname "$0")" && pwd)
C=$HOME/bench5080-pr27495/datasets/coco-val2017
grep -c '^OK' $C/fetch.out | grep -qx 5 || { echo "fetch not verified"; exit 1; }
mkdir -p $B/weights && for m in n s m; do cp $C/dl/yolo26$m-seg.pt $B/weights/; done
cp $C/downloads.csv $B/logs_downloads.csv
cd $B/coco && ./run.sh base prep_data.py $C/coco tree_base/ultralytics/cfg/datasets/coco.yaml lists > $B/prep_lists.log 2>&1
echo "prep rc=$?"; cat lists/subsets.json | head -c 600; echo
