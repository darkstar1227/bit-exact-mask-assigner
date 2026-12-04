# RTX 5080 benchmark: YOLO and measurement settings

All values are read from the run outputs of pass 3 (`results/20261203-062447`) and from `scripts/run_all.sh`
defaults. They are the same for every arm (orig, main, v3) unless noted.

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5080, 15.6 GiB, compute capability 12.0, power limit 360 W |
| Driver / CUDA (PyTorch build) / cuDNN | 615.71.09 / 12.8 / 9.7.1 |
| CPU / RAM | Intel Core i7-14700 (28 logical CPUs) / 30.4 GiB |
| OS / kernel | Ubuntu 26.04.1 LTS / 7.0.0-44-generic |
| Python / PyTorch / numpy / Ultralytics | 3.11.18 / 2.7.1+cu128 / 2.4.6 / 8.4.225 |
| Environment variables | `YOLO_OFFLINE=1`, `YOLO_AUTOINSTALL=0`, `TORCH_DISABLE_NATIVE_JIT=1`, `PYTHONDONTWRITEBYTECODE=1` |

## Arms

| Arm | `ultralytics/utils/tal.py` | sha256 prefix |
|---|---|---|
| orig | `abbb1d5f6` (before the #27435 merge; equals v8.4.220) | `f4a1d6efc122` |
| main | `d0a5f0415` (8.4.225) | `24b72bb41ff0` |
| pr (v2) | `e50a0adc9` (PR #27495 head) | `fb004eddf47f` |
| rec | sync-study prototype (PR file at `a49c25ce7` + variants) | `8fb7adb08e79` |
| v3 | `47ff30051` | `24844d82745b` |

Only `tal.py` differs between arms. The rest of the Ultralytics tree is main (`d0a5f0415`).

## Training A/B (`train_ab.py` → `train_worker.py`, the `yolo segment train` path)

Call: `YOLO("yolo26n-seg.pt").train(data="coco128-seg.yaml", epochs=5, imgsz=640, batch=8, amp=<1|0>, workers=4,
seed=0, deterministic=True, plots=False, val=True, device="0", fraction=1.0, verbose=False)`

| Setting | Value |
|---|---|
| Model / data | `yolo26n-seg.pt` (pretrained) / `coco128-seg` (128 images, train = val) |
| Arms | orig, main, v3 |
| Precision | AMP and FP32 (`amp=True` / `amp=False`) |
| Repeats | 3 per arm and precision (18 runs); arm order rotated per repeat, AMP/FP32 order reversed on odd repeats |
| Timed iterations | 65 per run, after 10 warm-up iterations (`--warmup_it 10`) |
| s/it | median time between consecutive `on_train_batch_start` callbacks |
| Memory | `torch.cuda.max_memory_allocated` / `max_memory_reserved` over training epochs |
| Identity check | 20 warm-up `pair_overlaps` calls bit-compared, `results.csv` losses, `last.pt` bytes, all against main run 1 of the same precision |

Resolved training arguments (from each run's `args.yaml`; the 18 runs differ only in `amp`, `name` and `save_dir`).
Values left at the Ultralytics 8.4.225 default are included so the run can be reproduced exactly:

```yaml
task: segment
mode: train
epochs: 5
batch: 8
imgsz: 640
device: '0'
workers: 4
seed: 0
deterministic: true
amp: true            # false for the FP32 runs
fraction: 1.0
val: true
plots: false
pretrained: true
optimizer: auto
cos_lr: false
close_mosaic: 10
rect: false
cache: false
single_cls: false
multi_scale: 0.0
compile: false
overlap_mask: true
mask_ratio: 4
dropout: 0.0
max_det: 300
lr0: 0.01
lrf: 0.01
momentum: 0.937
weight_decay: 0.0005
warmup_epochs: 3.0
warmup_momentum: 0.8
warmup_bias_lr: 0.1
nbs: 64
box: 7.5
cls: 0.5
dfl: 1.5
hsv_h: 0.015
hsv_s: 0.7
hsv_v: 0.4
degrees: 0.0
translate: 0.1
scale: 0.5
shear: 0.0
perspective: 0.0
flipud: 0.0
fliplr: 0.5
bgr: 0.0
mosaic: 1.0
mixup: 0.0
cutmix: 0.0
copy_paste: 0.0
copy_paste_mode: flip
auto_augment: randaugment
erasing: 0.4
```

The full 116-key file of every run is `results/20261203-062447/train_ab/runs/<run>/args.yaml`.

## Per-call replay (`capture.py` → `percall_replay.py`)

| Setting | Value |
|---|---|
| Capture | the same training call as above with `epochs=4`, `val=False`, `seed=0`, `deterministic=True`; the first 32 `pair_overlaps` training calls of each precision are saved (inputs copied to the host; this run is not timed) |
| Rounds | 30 interleaved rounds, arm order shuffled each round (fixed RNG seed) |
| Timing | CUDA events around one call (median over calls of the per-call median); host time until return; host time until the device is drained |
| Peak | allocation increase during the call |
| Identity | every timed call compared bit for bit with main |

## Host-sync profile (`profile_calls.py`)

16 captured calls per precision, `torch.profiler` with CPU+CUDA activities plus `torch.cuda.set_sync_debug_mode`.
`syncs` counts `cudaStreamSynchronize` per call (medians).

## Synthetic per-call (`synth.py` → `synth_percall.py`)

| Setting | Value |
|---|---|
| Workloads | tiny, small, mixed, few, medium, large, huge at 640 px, batch 8; small and large also at batch 16 |
| Generator | `synth.gen(kind, batch, imgsz, seed=0)`; 8400 anchors at 640 px, 160×160 prototype grid |
| Rounds | 3 warm-up + 30 timed rounds, arm order shuffled each round; per-case time cap 60 s |
| Precision | AMP and FP32 |

## GPU idle check

Before every step, `gpu_idle.py` confirmed no other process on the GPU (27 checks, 0 busy in pass 3).

## SpaceNet 7 (SN7) buildings (prepared 2026-12-03; RTX 5080 results in `results/sn7-tiles512-20261203-164550/`)

Purpose: many small objects per image, where the faster `pair_overlaps` should help most. Same harness, other data:
`run_all.sh` with `DATA`, `IMGSZ`, `BATCH` (and `WEIGHTS`) set; everything else is identical to the coco128-seg runs above.

| Item | Value |
|---|---|
| Source | `https://spacenet-dataset.s3.amazonaws.com/spacenet/SN7_buildings/tarballs/SN7_buildings_train.tar.gz` (public bucket, no account), 9,161,814,623 bytes (size checked, `gzip -t` ok), CC BY-SA 4.0 |
| Layout (real) | `train/<AOI>/` for 60 AOIs, each with `images/` (4-band uint8 GeoTIFF, 1,423 files in total), `images_masked/` (1,423), `labels/` (2,846: `_Buildings` and `_UDM` GeoJSON in geo coordinates), `labels_match/` (1,423, geo), `labels_match_pix/` (1,423, **pixel coordinates**), `UDM_masks/` (only 201 files: one per cloudy image, no file = no cloud). 19 GB extracted. |
| Image sizes | not all 1024x1024: 1024x1024 996, 1024x1023 162, 1023x1024 216, 1023x1023 49 (of the 1,423); 24 or 25 months per AOI (1,423 / 60) |
| Image read | `cv2.imread` reads the TIFF (IMREAD_COLOR gives 3 channels, the alpha band is dropped); libtiff warns about GeoTIFF tags (silenced). Images are written as 3-channel PNG (`cv2.imwrite`, compression 1). |
| Converter / stats | `scripts/sn7_convert.py`, `scripts/sn7_stats.py` (numpy + cv2 only); run under `nice -n 19 ionice -c3`, no GPU |
| Labels | `labels_match_pix` GeoJSON, one class `building` (id 0), polygons as normalized `x y` pairs in `.txt` |
| Polygon rules | Polygon: outer ring only (holes ignored: 320 holes in the 120 chosen label files). MultiPolygon: every part's outer ring would become its own instance (none occurred). Closing vertex removed; fewer than 3 vertices or zero area dropped (0 dropped of 596,431 features). Sutherland-Hodgman clipping to the image or tile (exact for the convex pieces; a concave polygon cut by a tile edge can keep zero-width bridges that do not change its area) |
| Split | by AOI, seed 0 (`random.Random(0).shuffle` of the sorted AOI names): 48 train AOIs, 12 val AOIs (`val_frac 0.2`); an AOI is never in both |
| Benchmark subset | 2 months per AOI: the AOI's months are cut into 2 equal consecutive windows, from each the month closest to the window centre (cloud fraction from `UDM_masks`, absent = 0; a month above 5 % would be skipped, max chosen 4.5 %, 7 of the 120 chosen files have a UDM file). 120 images in total (96 train, 24 val); months used cluster at 2018-06 (33) and 2019-07 (34) with 2018-02/04/05/07/10 and 2019-03/04/05/06/08 for the rest. Exact list: `sn7/sn7_manifest.json` (per file: AOI, split, month, cloud fraction, size, polygons read) |
| Variant `full` | the 120 images at native size (1024x1024 or 1023-1024), train at `imgsz 1024`; no area threshold, all 596,431 features kept |
| Variant `tiles512` | non-overlapping 512x512 tiles of the same images (4 per image; the 1023-px images are padded with black on the bottom/right, 1 px at most), 480 tiles (384 train, 96 val), train at `imgsz 512`. Polygons clipped to the tile; a piece cut by a tile edge with area < 3 px^2 is dropped (3,534 pieces), 14 zero-area touches dropped; polygons wholly inside a tile are kept at any size, so both variants hold the same small buildings. 4 tiles have no building (kept as background). 597,555 instances written (a building cut by a tile edge counts in each tile) |
| Dataset YAMLs | `yolo/sn7_full.yaml`, `yolo/sn7_tiles512.yaml` (absolute `path`, `train: images/train`, `val: images/val`, `names: {0: building}`) |

### Label statistics (`sn7/sn7_stats.md`, from the written label files)

Area in input px^2 (the label polygon area; `imgsz` equals the native size, so no rescaling). COCO small < 32^2 = 1,024,
medium 1,024 to 9,216, large >= 9,216.

| Variant | Split | Images | Instances | Per image mean | Median | p95 | Max | Images > 2,000 | Small / medium / large % | Median area px^2 |
|---|---|---|---|---|---|---|---|---|---|---|
| full | train | 96 | 438,026 | 4,562.8 | 3,062 | 13,938 | 16,329 | 66 | 100.0 / 0.0 / 0.0 | 8 |
| full | val | 24 | 158,405 | 6,600.2 | 6,047 | 15,405 | 16,700 | 18 | 100.0 / 0.0 / 0.0 | 8 |
| tiles512 | train | 384 | 439,008 | 1,143.2 | 611 | 4,310 | 12,168 | 64 | 100.0 / 0.0 / 0.0 | 8 |
| tiles512 | val | 96 | 158,547 | 1,651.5 | 1,214 | 4,199 | 8,265 | 30 | 100.0 / 0.0 / 0.0 | 8 |

(medium share is below 0.05 % in all four rows). Many images exceed 2,000 instances, so the memory question below applies
to nearly every batch. Ultralytics' dataloader does not cap ground truth (`max_det` only limits predictions).

### Memory and batch size

`SegTaskAlignedAssigner` holds several (batch, n_max_boxes, anchors) tensors; the mask loss holds (foreground anchors,
(imgsz/4)^2) tensors per image. Anchors are 8,400 at 640 px, scaling with (imgsz/640)^2 (21,504 at 1024, 5,376 at 512);
the prototype grid is (imgsz/4)^2 (65,536 at 1024, 16,384 at 512). Mosaic shows up to four images in one sample (scale 0.5),
so the ground truth per training sample reaches 4x the per-image count. `sn7_stats.py` prints a rough estimate from these
shapes (not calibrated); it was checked on an NVIDIA GB10 with the real converted data, one epoch each, `YOLO().train` through
`train_ab.py`, `val=1` (GB10 has 121 GB, so this measures the need, not an OOM):

| Variant | Batch | torch peak allocated (AMP / FP32) GiB | torch peak reserved (AMP / FP32) GiB | s/it (AMP / FP32, shared GB10) |
|---|---|---|---|---|
| tiles512 | 1 | 2.2 / 2.2 | 6.7 / 4.3 | 0.19 / 0.16 |
| tiles512 | 2 | 3.1 / 3.3 | 5.8 / 5.2 | 0.35 / 0.41 |
| tiles512 | 4 | 6.4 / 6.8 | 10.5 / 10.6 | 0.45 / 0.54 |
| tiles512 | 8 | 9.5 / 10.2 | 17.5 / 18.2 | 0.95 / 1.06 |
| full (1024) | 1 | not recorded (the run ended in validation, see below) | 46.8 / 34.5 (training epoch finished, 48 its) | |
| full (1024) | 2 | not recorded | 54.1 / 47.8 | |

Recommendation (RTX 5080, 15.6 GiB): `tiles512`, `imgsz 512`, **batch 4** (peak allocated 6.8 GiB, reserved 10.6 GiB,
FP32 worst). Batch 8 allocates 10.2 GiB but reserves 17.5 to 18.2 GiB on the GB10 (fragmentation from the varying
ground-truth counts), so it may OOM on 16 GiB; if wanted, try `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` first. The
numbers come from 48 iterations per run (random mosaics), a 5-epoch run draws more and can peak higher. `full` at `imgsz
1024` does **not fit** 16 GiB even at batch 1 (4,563 instances per image on average, up to 16,700, and up to four images
per mosaic: reserved 34 to 47 GiB at batch 1); on the GB10 the dataloader workers were killed by the host during the
validation phase after the training epoch (host memory pressure, not investigated further). The harness works for 1024
(dry run on a smaller 1,177 to 2,014 instances-per-image subset: batch 2, peak allocated 9.9 GiB, all steps rc=0), but the
real `full` set needs a larger GPU or a smaller batch with `mosaic=0` and fewer instances; it is not recommended on the 5080.

### Dry run (shared NVIDIA GB10, `ALLOW_BUSY=1`, QUICK sizes; timings are not results)

Three complete AOIs (2 train, 1 val, 6 months each): `QUICK=1 STEPS="env capture routes replay profile train"
ARMS=main,orig,v3 TRAIN_ARMS=orig,main,v3` on `tiles512` (`IMGSZ=512 BATCH=8`) and `full` (`IMGSZ=1024 BATCH=2`), `EPOCHS=2`:
all steps rc=0 for both; every captured call takes the **crop** route in v3 (16 of 16 captured calls per variant, AMP and
FP32; `main` and `orig` take the dense path); v3 == main bit for bit on all replayed calls and all 32 route-check cases,
`orig` == main too; training identity (orig, v3 vs main): warm-up calls 6/6, losses and last.pt equal. Per-call replay
(CUDA-event ms, median over 8 calls, main / orig / v3): tiles512 AMP 39.2 / 53.5 / 18.5, FP32 36.2 / 48.8 / 25.7;
full AMP 104.4 / 147.7 / 27.7, FP32 109.0 / 166.4 / 30.9 (both variants ran at the same time on a shared GPU).
