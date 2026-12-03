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
