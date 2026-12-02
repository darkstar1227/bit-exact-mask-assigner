# COCO-seg experiments (public data)

Date: 2026-12-02 (rerun; the results from 2026-12-01 are in the git history). The patch is `code/pair_overlaps_patch.py`, sha256 prefix
`d0a500d3ec1223e2` (includes the supported-range check and the fallback). The host is one NVIDIA GB10. Two idle processes from other users were present during the runs (see the end of this file). For the environment see `results/env.json`: driver 580.173.02,
CUDA 13.0, torch 2.14.1+cu130, cuDNN 92400, Ultralytics 8.4.220, Python 3.12.3, Ubuntu 24.04.4, aarch64.

The three compared arms:

- **original**: the `SegTaskAlignedAssigner.pair_overlaps` from the unmodified Ultralytics 8.4.220 wheel
  (`tal.py` sha256 `f4a1d6ef…`).
- **#27435**: the same file with one line changed. In `union`, `pm.sum(-1)` is replaced by `pmt.sum(1, dtype=torch.float)`
  (`tal.py` sha256 `24b72bb4…`).
- **patch**: the unmodified 8.4.220 tree, with `code/pair_overlaps_patch.py` (monkeypatch) enabled by import.

## Summary of results

- Bit-identical: in 900 calls from real COCO training, #27435 and patch have 0 mismatches. For end-to-end training, the results.csv, the final val metrics and the
  weight tensor hashes are identical across original, original rerun, #27435 and patch. With overlap_mask False, original and patch are also identical.
- The comparison is not vacuous: in the 900 per-call comparisons and in all patch training runs (7,512 calls in total), the number of calls that fell back (called original directly) is 0.
- Versus original: across the 16 settings, the mean time per call is 2.00–4.16 times faster (median 3.17), and peak memory is 1/1.35 to 1/4.8 of original.
- Versus #27435: 1.27–2.52 times faster (median 2.05). Of the 96 replayed calls, 12 are slower than #27435. All are 640/b8, AMP off, plain dense
  path, and at most 1.9% slower (ratio 1.019). With AMP on, patch has the lowest peak in every setting. With AMP off, b8 is 3.1% lower than #27435, and b16 and 1280 are 4.1–6.4% higher.
- Training level: patch is the fastest for every model, 4.0–9.2% faster per iteration than #27435 and 9.4–20.3% faster than original. Reserved memory is almost the same as
  #27435 (for example 2902 vs 2922 MiB, 3740 vs 3812 MiB). The large drop from original (for example 10644 → 3740 MiB)
  comes mainly from #27435 itself.

## Data and downloads

Only public files were downloaded. URLs, byte counts and sha256 are in `results/downloads.csv`:

- COCO 2017 `val2017.zip` (815.6 MB).
- Ultralytics `coco2017labels-segments.zip` (176.7 MB). Only `labels/val2017` was extracted, plus the accompanying `val2017.txt`,
  `LICENSE` and `README.txt`.
- Official weights `yolo26{n,s,m}-seg.pt` (Ultralytics assets v8.4.0).
- `Arial.ttf` (Ultralytics asset). It was placed beforehand so that training does not download it.

train2017 was not used. All runs set `YOLO_OFFLINE=1`. The number of occurrences of `Downloading` in the 74 logs is 0
(`results/raw/log_checks.json`).

The subsets are as follows (`results/subsets.json`). val2017 was sorted by file name and split, and the subsets do not overlap:

| Use | Images | Range | Instances |
|---|---|---|---|
| e2e train | first 4000 | 000000000139 … 000000463037 | 29,123 |
| e2e val | last 1000 | 000000463174 … 000000581781 | 7,212 |
| per-call / speed train | first 256 | 000000000139 … 000000026564 | 1,814 |
| per-call val | 64 (first 64 of e2e val) | 000000463174 … 000000469192 | 545 |

Training on val2017 images is acceptable here, because the goal is to verify equivalence and speed, not to report accuracy.

## 1. Per-call bit comparison on real training calls (`scripts/percall.py`)

Each setting runs one training epoch: starting from pretrained weights, seed 0, deterministic, `workers=0`, mosaic on. Training is driven by
original. At each call to `pair_overlaps` (one2many and one2one in training, and the loss in the in-epoch val), #27435 and patch each run once on the
same inputs and the same autocast state. Their outputs are then compared with the output of original for dtype, shape and every bit. The comparison uses a `uint8` view,
so even the bits of a NaN must be identical.

There are 16 settings: yolo26n/s/m-seg × imgsz 640 × batch 8/16 × AMP on/off, plus n 1280 b8 (AMP on/off), n 1280 b16 (AMP),
and m 1280 b8 (AMP). The result is **900 calls, with 0 mismatches for both #27435 and patch** (`results/percall_equality.csv`). No output
contains NaN. Each call also records the `_supported` decision of patch: all 900 are within the supported range, and there are 0 fallbacks (`fallback_calls` column).

Path distribution taken by patch: crop-window 654 calls, FP16 row-block 117 calls, plain dense (FP32 logits) 123 calls, 6 calls in which one call
contains both kinds of dense chunk, and 0 calls with no mask pair.

The number of candidate pairs is exactly the same across the three models. The reason is that `indices = mask_gt.nonzero()` depends only on whether an anchor falls inside a ground-truth
box, and not on the model output. The three models use the same data and seed.

## 2. Per-call time and peak memory (`scripts/replay.py`)

For each setting, 6 calls are saved from training (covering both one2many topk 10 and one2one topk 7). They are then replayed in a separate process: 2 warm-up rounds first,
then 20 interleaved measurement rounds, rotating the arm order each round, timed with CUDA events.

- Time: the table shows the mean over the 6 calls of each call's minimum.
- Peak: each arm is run separately once, and the increase in `max_memory_allocated` is measured.
- The 96 replayed calls are again all bit-identical.
- The per-call minimum and median are in `results/percall_timing_calls.csv`.

| Model | imgsz | batch | AMP | original ms | #27435 ms | patch ms | peak MiB orig / #27435 / patch | × vs orig | × vs #27435 |
|---|---|---|---|---|---|---|---|---|---|
| n | 640 | 8 | on | 18.42 | 10.91 | 6.05 | 1157 / 343 / 242 | 3.05 | 1.81 |
| n | 640 | 8 | off | 20.81 | 13.25 | 10.43 | 1160 / 528 / 512 | 2.00 | 1.27 |
| n | 640 | 16 | on | 28.76 | 17.10 | 8.09 | 1391 / 535 / 393 | 3.56 | 2.11 |
| n | 640 | 16 | off | 32.15 | 20.56 | 10.20 | 1371 / 694 / 728 | 3.15 | 2.02 |
| n | 1280 | 8 | on | 51.65 | 31.21 | 12.66 | 1359 / 720 / 536 | 4.08 | 2.47 |
| n | 1280 | 8 | off | 60.15 | 39.72 | 19.34 | 1360 / 947 / 1008 | 3.11 | 2.05 |
| n | 1280 | 16 | on | 98.37 | 59.58 | 23.67 | 1472 / 795 / 612 | 4.16 | 2.52 |
| s | 640 | 8 | on | 18.64 | 11.08 | 5.96 | 1159 / 344 / 241 | 3.13 | 1.86 |
| s | 640 | 8 | off | 20.93 | 13.35 | 10.36 | 1158 / 527 / 511 | 2.02 | 1.29 |
| s | 640 | 16 | on | 29.13 | 17.41 | 7.94 | 1375 / 535 / 389 | 3.67 | 2.19 |
| s | 640 | 16 | off | 32.68 | 20.93 | 10.19 | 1393 / 705 / 734 | 3.21 | 2.05 |
| m | 640 | 8 | on | 18.23 | 10.79 | 6.00 | 1130 / 338 / 237 | 3.04 | 1.80 |
| m | 640 | 8 | off | 20.92 | 13.32 | 10.41 | 1161 / 528 / 512 | 2.01 | 1.28 |
| m | 640 | 16 | on | 28.86 | 17.16 | 8.14 | 1374 / 534 / 392 | 3.54 | 2.11 |
| m | 640 | 16 | off | 32.56 | 20.85 | 10.24 | 1378 / 698 / 732 | 3.18 | 2.04 |
| m | 1280 | 8 | on | 52.08 | 31.38 | 12.98 | 1406 / 732 / 546 | 4.01 | 2.42 |

With AMP off, all calls at batch 16 and at 1280 take the crop-window path. The peak of patch is 4.1–6.4% higher than #27435, but it is still about 2 times faster. In the other
settings, the peak of patch is lower than #27435.

Per call (minimum over 20 rounds for each arm), the patch/#27435 time ratio is 0.36–1.02 (median 0.48), and patch/original is 0.22–0.66.
The 12 calls with a ratio above 1 are all in 640/b8, AMP off, plain dense path (4 calls for each of the three models), at most 1.019.

## 3. Training speed and reserved memory (`scripts/e2e_train.py`, 1 epoch on 256 images)

The three arms are repeated 3 times with rotating order: original/#27435/patch, then #27435/patch/original, and finally patch/original/#27435.

- s/it: take the median s/it of each run, then the minimum over the 3 repeats.
- reserved: read `torch.cuda.memory_reserved()` at the end of the first and of the last iteration.
- In the 9 runs of each setting, the final weight hashes are all identical. Each patch run records `patch_calls` and `patch_fallback_calls`, and the fallback count is 0.
- Timing runs from `on_train_batch_start` to `on_train_batch_end`, that is, the time after the data loader hands over the batch. It does not include data loading.
- The full table is in `results/speed_runs.csv`.

| Model | batch | s/it orig / #27435 / patch | reserved MiB first → last: orig | #27435 | patch |
|---|---|---|---|---|---|
| n | 8 | 0.1281 / 0.1133 / 0.1029 | 3152 → 5182 | 2208 → 2922 | 2108 → 2902 |
| n | 16 | 0.2488 / 0.2154 / 0.1982 | 5636 → 7712 | 4204 → 4662 | 4248 → 4538 |
| s | 8 | 0.1709 / 0.1569 / 0.1457 | 4212 → 9200 | 3432 → 4590 | 3376 → 4482 |
| m | 8 | 0.2733 / 0.2579 / 0.2476 | 6818 → 9868 | 6050 → 6984 | 5932 → 6958 |

## 4. End-to-end training equivalence (`scripts/e2e_train.py`)

Settings:

- Model: yolo26n-seg, starting from COCO pretrained weights (80 classes).
- Data: the 4000 training and 1000 validation images described above.
- Parameters: 3 epochs, imgsz 640, batch 8, seed 0, `deterministic=True`, `workers=0`, AMP on (AMP check passed),
  `plots=False`.
- `close_mosaic=1`: epochs 1–2 use mosaic, and epoch 3 turns it off.
- After training, one val run is done with `best.pt` on the 1000 validation images.
- The runs are executed one after another. The s/it timing is the same as in Section 3 (no data loading).

| Run | overlap_mask | results.csv max diff vs base (all columns but time) | box mAP50 / 50-95 | mask mAP50 / 50-95 | last.pt / best.pt tensor sha256 | s/it | reserved MiB first → last |
|---|---|---|---|---|---|---|---|
| original | True | (base) | 0.536816 / 0.382913 | 0.509880 / 0.320986 | `f04a9621249b9ddb` / `17ff18b7829d7d54` | 0.1195 | 2860 → 10644 |
| original rerun | True | 0 | same | same | same | 0.1190 | 2860 → 10644 |
| #27435 | True | 0 | same | same | same | 0.1067 | 2006 → 3812 |
| patch | True | 0 | same | same | same | 0.0998 | 2010 → 3740 |
| original | False | (base) | 0.533467 / 0.384136 | 0.506190 / 0.320231 | `9545776e6db14974` / `d512aca7b4c9b051` | 0.1203 | 2854 → 10636 |
| patch | False | 0 | same | same | same | 0.1009 | 2020 → 3748 |

- How the hash is computed: all `state_dict` tensors of the model in the checkpoint, concatenated in their stored dtype (3,147,710 elements in total), hashed with sha256 together with the key names
  and dtypes.
- The final checkpoint is stripped and has no other tensors.
- The hashes of the raw `.pt` files are not compared, because the checkpoint contains a date.
- `results/raw/log_checks.json` records the following checks:
  - Among the 74 logs, all 14 patch runs have the patch-enabled message, and no non-patch run has it.
  - The fallback count of every patch run is 0 (3,378 calls for each e2e run, 36–72 calls for the speed runs).
  - Traceback count is 0 in all logs.
  - Every e2e run has 1500 iterations with the batch fixed at 8, and the batch was not reduced because of OOM.

## GPU load

`results/raw/gpu_load_smi.log` records 74 nvidia-smi readings, taken before and after each run. Every reading shows only two processes from other users
(318 MiB and 3196 MiB, unchanged throughout), and no other process appeared. The median GPU utilization is 0%. Non-zero readings (21–93%) almost all occur right after
a per-call comparison run ended, and the speed section has only two (41%, 3%). This rerun was needed because of the patch revision (adding the supported-range check). In the earlier 2026-12-01 run, the GPU had other jobs
(about 10.7 GiB, median utilization 92%). This time it was less busy, so the absolute times are shorter than before.

When quoting times, we still recommend the minimum and the ratios. The memory numbers are not affected by other processes.

## Files

- `scripts/`:
  - `run.sh`: points PYTHONPATH at the given tree. The interpreter is passed with `PY=`.
  - `prep_data.py`, `percall.py`, `replay.py`, `e2e_train.py`, `common.py`, `env_info.py`.
  - `queue.sh`: the full queue that was actually run.
  - `summarize.py`: produces the tables from the raw results. `python scripts/summarize.py results/raw <out>` reproduces all the CSVs and `tables.md` in `results/`,
    confirmed byte-identical with cmp.
- `results/`:
  - `tables.md` and the CSVs: `percall_equality`, `percall_timing`, `percall_timing_calls`, `speed_runs`, `e2e`.
  - `env.json`, `subsets.json`, `downloads.csv`.
  - `raw/`: the JSON and results.csv of each run, `log_checks.json`, and the GPU load log.
- Rerun steps:
  1. Build `tree_base/` from the `ultralytics-8.4.220` wheel. `tree_fix/` is the same, but with the one line above changed.
  2. Put requests, urllib3, idna, charset_normalizer and certifi (pure Python) in `deps/`.
  3. Put `polars_shim/` in place. The host venv has no polars, and Ultralytics uses it only to write results.csv into the checkpoint.
  4. Put `cfg/Ultralytics/Arial.ttf`, the weights and the COCO directory structure in place.
  5. Run `prep_data.py` and `queue.sh`.

## Cleanup

The working directory used for the rerun (tree, deps, weights, all training runs and checkpoints, call dumps, logs) was deleted entirely after the results were copied back. The tensor
hashes are recorded in the table above. Only the COCO data directory remains on the host (val2017 images and annotations, the two zips, and the train2017 download for arXiv v2).
No process from these experiments is still running.
