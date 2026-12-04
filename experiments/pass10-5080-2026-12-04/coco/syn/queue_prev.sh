#!/bin/bash
# Synthetic per-call benchmark (Table tab:percall), same configurations as the earlier table. Runs in the COCO work dir W
# (tree_base/, tree_fix/, deps/, run.sh, pair_overlaps_patch.py). usage: PY=<python> W=<workdir> ./queue.sh > log 2>&1
set -u
cd "$W"
R="./run.sh"; FIX=tree_fix/ultralytics/utils/tal.py; P=pair_overlaps_patch_prev.py; O=syn_prev; mkdir -p $O
echo "== START $(date -Is) patch sha256 $(sha256sum "$P" | cut -c1-16)"
b() { local tag=$1; shift; $R base syn/bench.py --fix_tal $FIX --patch $P --out $O/$tag.json "$@" > $O/$tag.log 2>&1
      echo "$tag rc=$?"; grep -h -E "eq OK|Error|Traceback|Assertion" $O/$tag.log; }
for amp in 1 0; do
  for sz in 640 1280; do for bs in 8 16; do b large_${sz}_b${bs}_amp$amp --work large --imgsz $sz --batch $bs --amp $amp; done; done
  b small_1280_b16_amp$amp --work small --imgsz 1280 --batch 16 --amp $amp
  b mix_640_b8_amp$amp --work small,medium,mixed,huge,tiny --imgsz 640 --batch 8 --amp $amp
  b tiers_640_b8_amp$amp --work large,huge --imgsz 640 --batch 8 --rounds 8 --tiers 25,23 --amp $amp
done
for bs in 32 64; do b medium_640_b${bs}_amp1 --work medium,huge --imgsz 640 --batch $bs --rounds 8 --amp 1; done
echo "== SYN_DONE $(date -Is)"
