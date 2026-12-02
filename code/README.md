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
differs from the expected upstream source, it logs a warning and leaves the original method in place.

## Tested versions

- Ultralytics 8.4.220 (the `tal.py` file is byte-identical to upstream main 8.4.222), torch 2.14.1+cu130.
- Hardware: NVIDIA GB10 (CUDA, with and without AMP) and its CPU, synthetic inputs only.
- Equality (bitwise: same dtype, shape and bytes as the original method, on the same machine): 0 mismatches in 615 runs
  on cancellation-prone synthetic inputs: 87 on CPU and 522 on CUDA
  (FP32 and AMP, normal and two forced low memory tiers, 3 seeds, bool and float ground truth, 160², 320², 640² and
  rectangular grids, `mw` 2048 and 2100, batch 1 to 64, boxes covering or exceeding the grid, NaN/inf boxes, zero
  pairs, more ground-truth slots than `n_max_boxes`), plus 6 CUDA runs whose ground-truth flat index exceeds `2**31`.
  Every run is repeated with int64 indices forced. Scripts and raw results: `experiments/exactness/`.
- Regression tests: `python code/tests/test_edges.py [--device cuda]` (67 cases: the five counterexamples from the
  2026-12-02 review, plus random cases that force each route with FP16, BF16, FP32 and FP64 boxes). All pass on CPU
  and CUDA.
- End-to-end training, COCO, this file: 3-epoch fine-tune of yolo26n-seg on a val2017 split; metrics and every
  checkpoint tensor identical to the original (`experiments/coco/`).
- End-to-end training, synthetic, previous revision (sha256 `66e8a0a8…`; for the FP32 boxes and mask scale that the
  loss passes on CUDA it executes the same operations as this file): `yolo26n-seg.yaml` from scratch, seed 0, deterministic, AMP on, imgsz 640,
  batch 8, 3 epochs, two synthetic sets (small and large objects) × `overlap_mask` True / False. Original vs patch:
  `results.csv` (all columns but time), final validation metrics and every model tensor of `last.pt` and `best.pt`
  identical in all 4 pairs; an original-vs-original rerun is identical too. The raw `.pt` file hashes differ between
  any two runs, two original runs included, because the checkpoint stores a date and timings. The row-block code ran
  in the large-object runs.
- Not yet run on the RTX 3060 Ti / torch 2.6.0+cu124 environment. Before relying on it there, run one short training
  with and without the patch and compare `last.pt` hashes.

## Speed (GB10, 2026-12-02, minimum over interleaved rounds)

Milliseconds per call / peak MiB, synthetic inputs, normal memory tier. "#27435" is upstream with its one-line fix.
Source and the full table: `experiments/synthetic-percall/`.

| Case | AMP | Original | #27435 | This file |
|---|---|---|---|---|
| large boxes, 640, b8 | on | 43.9 / 1420 | 25.5 / 779 | 18.4 / 575 |
| large boxes, 640, b16 | on | 80.5 / 1461 | 46.6 / 797 | 32.7 / 593 |
| large boxes, 1280, b8 | on | 155.0 / 1879 | 91.4 / 1016 | 67.6 / 803 |
| large boxes, 1280, b16 | on | 279.4 / 1942 | 163.8 / 1079 | 128.1 / 931 |
| small boxes, 640, b8 | on | 33.1 / 1313 | 19.4 / 604 | 6.0 / 423 |
| mixed, 640, b8 | on | 51.8 / 1286 | 30.1 / 714 | 13.7 / 521 |
| medium, 640, b64 | on | 42.1 / 1427 | 25.7 / 778 | 18.4 / 645 |
| large boxes, 640, b8 | off | 48.9 / 1419 | 30.5 / 1030 | 30.6 / 1031 |
| large boxes, 1280, b16 | off | 314.1 / 1942 | 197.7 / 1378 | 151.2 / 1551 |
| small boxes, 1280, b16 | off | 250.7 / 1458 | 160.0 / 1021 | 44.3 / 1031 |
| mixed, 640, b8 | off | 57.9 / 1287 | 36.0 / 943 | 16.8 / 975 |

Without AMP, large boxes at 640 run the same dense code as #27435, so the times match.

## How bit-identity is kept

Only the matrix product `coef @ proto` can change a bit. It is computed with the same operands, the same row count and
the same image chunks as upstream (upstream's fixed budget of `1 << 27` mask pixels decides the chunks, independent of
free memory). Everything after it is exact integer work or follows upstream's order. The free-memory tier only sizes
counting workspaces (index buffers, row-block products, ground-truth area chunks), never the logit product.

## Known limits

- Results are bit-identical to upstream only as far as the matrix product is: the patch never changes its shape. A
  different GPU, driver or torch build changes upstream's own bits too; compare the patch against the original on the
  same machine.
- Ground-truth masks must be binary (0/1 float or bool); soft masks would give different intersections. End-to-end
  training with `overlap_mask=True` and `False` gave identical results (see above).
- Peak memory for the logits of one chunk equals upstream's (about `1 << 27` elements). The patch does not lower that;
  it removes upstream's extra full-size temporary tensors and the int64 mask sums.
- Route choice, made once per call: the dense route when `K * mh * mw <= 2**25 + 4 * work` (`K` decoded anchors,
  `work` crop-window pixels), else the crop-window route. Inside the dense route, a chunk uses the row-block code only
  when the logits are FP16 (CUDA AMP), `m * mh * mw >= 2**20`, `mw <= 2048` and `mh * mw < 2**24`; otherwise (FP32
  logits, i.e. CPU or training without AMP, or `mw > 2048`) it runs the plain dense code of 824b0e7. FP32 row blocks
  were measured slower than the plain dense code, and BF16 is never used there because per-row counts above 256 are
  not exact in BF16.
- The crop-window route uses int32 index tensors only when every flat index, including its running offsets, stays
  below `2**31 - 1` minus one grid; otherwise it falls back to int64.
- Only `SegTaskAlignedAssigner` is patched (not pose, OBB or detection assigners).
- Lint with the Ultralytics ruff settings (line length 120): `uvx ruff check` and `uvx ruff format --check` with the
  Ultralytics `pyproject.toml`.
