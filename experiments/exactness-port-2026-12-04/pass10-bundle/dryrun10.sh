#!/bin/bash
# Dry run of pass 10 on an NVIDIA GB10 (correctness of paths and arms only; no timing is used): each script once, tiny sizes.
# usage: PY=<python> COCO=<dir with images/val2017 + labels/val2017> ./dryrun10.sh > logs/dryrun10.log 2>&1
set -u
B=$(cd "$(dirname "$0")" && pwd)
export PY
D=$B/dry; mkdir -p $D
r() { local n=$1; shift; echo "== $n $(date -Is)"; "$@" > $D/$n.log 2>&1; echo "   rc=$? $(grep -h -E "PERCALL|SUMMARY|FINAL|RUN|eq OK|eq=|Error|Traceback|ARM" $D/$n.log | tail -n 3 | cut -c1-300)"; }
cd $B/coco
r prep ./run.sh base prep_data.py $COCO tree_base/ultralytics/cfg/datasets/coco.yaml $D/lists 40 16 16 8
r percall ./run.sh base percall.py --model yolo26n-seg.pt --data $D/lists/percall.yaml --imgsz 640 --batch 8 --amp 1 \
  --fix_tal tree_fix/ultralytics/utils/tal.py --patch pair_overlaps_patch.py --out $D/pc --dump_n 2 --n_train 16
python3 - $D/pc/percall.json <<'EOF'
import json, sys, collections
j = json.load(open(sys.argv[1])); c = j["calls"]
print("   calls", len(c), "routes", dict(collections.Counter(x["route"] for x in c)),
      "bits_min", sorted({x.get("bits_min") for x in c}, key=str), "eq_patch", all(x["eq_patch"] for x in c),
      "eq_fix", all(x["eq_fix"] for x in c), "supported", all(x["supported"] for x in c))
EOF
r replay ./run.sh base replay.py --dumps $D/pc/dumps --fix_tal tree_fix/ultralytics/utils/tal.py \
  --patch pair_overlaps_patch.py --out $D/replay.json --rounds 2
r e2e_patch ./run.sh base e2e_train.py --arm patch --model yolo26n-seg.pt --data $D/lists/percall.yaml --project $D/e2e \
  --name patch --epochs 1 --close_mosaic 0 --patch pair_overlaps_patch.py
r e2e_fix ./run.sh fix e2e_train.py --arm fix --model yolo26n-seg.pt --data $D/lists/percall.yaml --project $D/e2e \
  --name fix --epochs 1 --close_mosaic 0 --patch pair_overlaps_patch.py
r syn ./run.sh base syn/bench.py --fix_tal tree_fix/ultralytics/utils/tal.py --patch pair_overlaps_patch.py \
  --out $D/syn.json --work small,large --imgsz 640 --batch 8 --amp 1 --rounds 1
r syn_prev ./run.sh base syn/bench.py --fix_tal tree_fix/ultralytics/utils/tal.py --patch pair_overlaps_patch_prev.py \
  --out $D/syn_prev.json --work small --imgsz 640 --batch 8 --amp 0 --rounds 1
r sync ./run.sh base sync_counts.py --fix_tal tree_fix/ultralytics/utils/tal.py --patch pair_overlaps_patch.py \
  --prev pair_overlaps_patch_prev.py --out $D/sync.json --dumps $D/pc/dumps --synth small:640:8:1,large:640:8:0
cd $B/rf
export YOLO_PT=$B/rf/yolo26n-seg.pt
r rf_final ./run.sh base probe.py --mode run --arm final --iters 3 --batch 8 --imgsz 640 --amp 1 \
  --patch $B/rf/pair_overlaps_patch.py --out $D/rf_final.json
r rf_capture ./run.sh base probe.py --mode capture --arm original --iters 4 --batch 8 --imgsz 224 --amp 1 \
  --dump_dir $D/rfd --dump_from 2 --dump_n 2 --out $D/rf_capture.json
r rf_replay ./run.sh base replay.py --dumps $D/rfd --fix_tal tree_fix/ultralytics/utils/tal.py \
  --patch $B/rf/pair_overlaps_patch.py --out $D/rf_replay.json --rounds 2
echo "== DRYRUN10_DONE $(date -Is)"
