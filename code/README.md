# pair_overlaps_patch.py

Drop-in monkeypatch for `ultralytics.utils.tal.SegTaskAlignedAssigner.pair_overlaps` (the mask-IoU assigner used by
segmentation training). It returns exactly the same tensor as upstream, but needs less memory and time, most of all when
boxes are small or batches are large. Nothing in the Ultralytics install, the venv or the training script is modified.

## Enable

Import the file before the model is built (the import enables the patch and logs one line):

```python
import sys

sys.path.insert(0, "/path/to/scripts/ultralytics-patches")
import pair_overlaps_patch  # noqa: F401, enables on import

from ultralytics import YOLO
```

Or by file path without touching `sys.path`:

```python
import importlib.util

spec = importlib.util.spec_from_file_location("pair_overlaps_patch", "/path/to/pair_overlaps_patch.py")
spec.loader.exec_module(importlib.util.module_from_spec(spec))
```

## Disable

- Environment variable: `PAIR_OVERLAPS_PATCH=0` before the import (the file then does nothing).
- At run time: `pair_overlaps_patch.disable()` restores the original method; `pair_overlaps_patch.enable()` applies it again.

## Supported domain

Every call first checks, from shapes and dtypes only (no device synchronization), that it lies in the domain where
bit-identity is argued:

- the prototype grid has at most `2**24` pixels;
- the box dtype is floating point, `mask_scale` promotes to it, and it represents every grid coordinate exactly
  (FP32/FP64 always; FP16 up to a grid side of 2048; BF16 up to 256);
- no autocast is active on a non-CUDA device type (upstream's `autocast(False)` only disables CUDA autocast).

Outside this domain the original method runs. Ultralytics training calls (FP32 boxes, CUDA AMP or FP32) are inside it.

## Safety check

`enable()` hashes the source of `SegTaskAlignedAssigner.pair_overlaps` and `TaskAlignedAssigner.pair_overlaps`. If either
differs from the accepted upstream sources, it logs a warning and leaves the original method in place.

Accepted sources, checked against every PyPI release from 8.4.205 to 8.4.226 (2026-12-03,
`experiments/rerun-v3-2026-12-03/results/hashes/`):

| Ultralytics | `SegTaskAlignedAssigner.pair_overlaps` | `tal.py` sha256 | patch |
|---|---|---|---|
| 8.4.205–8.4.208 | `86d2dcac…` | `95c142ef…` | off (source differs) |
| 8.4.209–8.4.223 | `ac67ed1f…` | `f4a1d6ef…` | on |
| 8.4.224–8.4.226 | `1cc0e9f7…` (one-line fix #27435, same bits) | `24b72bb4…` | on |

`TaskAlignedAssigner.pair_overlaps` (`7fb4d060…`), `ops.crop_mask` and `torch_utils.autocast`, which the patch also
uses, are identical across 8.4.209–8.4.226. The previous revision of this file (`d0a500d3…`) accepted 8.4.209–8.4.223
only and silently stayed off on 8.4.224 and later.

## Tested versions

This revision: sha256 prefix `eb84ad6ce01aa76d`, the algorithm of ultralytics PR #27495 commit `5651bdbf2` ported into
the patch file.

- Ultralytics 8.4.220 (`tal.py` byte-identical in 8.4.209–8.4.223) and 8.4.226 (`tal.py` byte-identical in
  8.4.224–8.4.226).
- Exactness on an NVIDIA GB10 (torch 2.14.1+cu130), `experiments/exactness-port-2026-12-04/`: bitwise equality with
  the original method (same dtype, shape and bytes, same machine) in every run:
  - regression tests `python code/tests/test_edges.py [--device cuda]`: 67 / 67 cases pass on CPU / CUDA;
  - cancellation-prone synthetic suite: 87 CPU runs (each also with int64 indices forced), 522 CUDA runs (FP32 and AMP,
    normal and two forced low memory tiers, 3 seeds; all three routes), 6 CUDA runs whose ground-truth flat index
    exceeds `2**31`; 0 mismatches;
  - non-bool masks (float, 0/255): 36 CPU and 72 CUDA runs, 0 mismatches (they run upstream's code);
  - adversarial calls: 1680 calls, 0 mismatches (`adv/`).
- Timing, memory and training on an RTX 5080 (torch 2.7.1+cu128), `experiments/pass10-5080-2026-12-04/`: every timed
  call checked bitwise first; COCO val2017 per-call identity on every call of 1-epoch training runs (yolo26n/s/m-seg),
  0 mismatches; 100-iteration synthetic training and a 3-epoch COCO fine-tune with identical losses, metrics and
  checkpoint tensors.
- Host synchronizations per call: 5 on every route, as upstream (`experiments/pass10-5080-2026-12-04/coco/sync_counts.json`).

## Speed (RTX 5080, 2026-12-03, synthetic inputs)

Milliseconds per call / peak allocation increase (MiB), bool masks, normal memory tier; every timed call was checked
bitwise first. "Original" is Ultralytics 8.4.220, "#27435" is 8.4.220 with the one-line fix. Selected rows; the full
table is in the paper and in `experiments/pass10-5080-2026-12-04/tables/`.

| Case | AMP | Original | #27435 | This file |
|---|---|---|---|---|
| tiny, 640, b8 | on | 88.7 / 2437 | 56.6 / 1431 | 7.0 / 521 |
| tiny, 640, b8 | off | 96.5 / 2436 | 64.3 / 1832 | 10.8 / 922 |
| small, 640, b8 | on | 9.9 / 1313 | 6.1 / 604 | 2.0 / 268 |
| small, 640, b8 | off | 11.0 / 1314 | 7.2 / 757 | 2.7 / 495 |
| mixed, 640, b8 | on | 15.0 / 1286 | 9.0 / 714 | 3.6 / 324 |
| large, 640, b8 | on | 12.8 / 1420 | 7.8 / 780 | 5.6 / 553 |
| large, 640, b8 | off | 14.3 / 1419 | 9.3 / 1031 | 9.4 / 1031 |
| large, 1280, b16 | on | 80.6 / 1942 | 48.8 / 1079 | 29.4 / 671 |
| small, 1280, b16 | on | 64.2 / 1458 | 39.3 / 791 | 7.2 / 373 |
| medium, 640, b64 | on | 12.5 / 1426 | 8.0 / 777 | 5.4 / 656 |
| huge, 640, b8 | on | 1.1 / 66 | 1.1 / 50 | 1.1 / 50 |

Without AMP, large boxes at 640 and calls with few anchor pixels run the same dense code as #27435, so the times match.

## How bit-identity is kept

Only the matrix product `coef @ proto` can change a bit. It is computed with the same operands, the same row count and
the same image chunks as upstream (upstream's fixed budget of `1 << 27` mask pixels decides the chunks, independent of
free memory). Everything after it is exact integer work or follows upstream's order. The free-memory tier only sizes
counting workspaces (index buffers, row-block products, ground-truth area chunks), never the logit product.

## Known limits

- Results are bit-identical to upstream only as far as the matrix product is: the patch never changes its shape. A
  different GPU, driver or torch build changes upstream's own bits too; compare the patch against the original on the
  same machine.
- Only bool ground-truth masks take the fast routes; masks of any other dtype (float, 0/255 `uint8`, also 0/1 stored as
  `uint8` or float) run upstream's own code, because the fast routes match upstream only for 0/1 values and a value
  test would need a host read. The segmentation loss builds bool masks in every accepted release (`loss.py`
  lines 699-703, identical in 8.4.209-8.4.226), so training always takes the fast routes. End-to-end training with
  `overlap_mask=True` and `False` gave identical results (see above).
- Peak memory for the logits of one chunk equals upstream's (about `1 << 27` elements). The patch does not lower that;
  it removes upstream's extra full-size temporary tensors and the int64 mask sums.
- Route choice, made once per call: the dense route when `K * mh * mw <= 3 * 2**23` (`K` decoded anchors) or when the
  crop windows cover more than a quarter of the anchor pixels (`K * mh * mw <= 4 * work`), else the crop-window route.
  Inside the dense route, a chunk uses row blocks only when the logits are FP16 (CUDA AMP), there are at most 64
  ground-truth slots per image, `m * mh * mw >= 2**20`, `mw <= 2048` and `mh * mw < 2**24`; otherwise it runs
  upstream's dense code. BF16 is never used there because per-row counts above 256 are not exact in BF16.
- The crop-window route uses int32 index tensors only when every flat index, including its running offsets, stays
  below `2**31 - 1` minus one grid; otherwise it falls back to int64.
- Only `SegTaskAlignedAssigner` is patched (not pose, OBB or detection assigners).
- Lint with the Ultralytics ruff settings (line length 120): `uvx ruff check` and `uvx ruff format --check` with the
  Ultralytics `pyproject.toml`.
