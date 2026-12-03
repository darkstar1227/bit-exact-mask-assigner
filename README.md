# bit-exact-mask-assigner

Code and experiments for the paper "Faster Mask-Aware Label Assignment for YOLO Instance Segmentation without Changing
a Single Bit" (Justin Lee). The paper is in `paper.pdf`; the arXiv link will be added here.

`code/pair_overlaps_patch.py` is a single-file, drop-in replacement for
`ultralytics.utils.tal.SegTaskAlignedAssigner.pair_overlaps` (Ultralytics 8.4.220–8.4.222). Inside its supported
domain it returns the same tensor as upstream, bit for bit, on the same machine and software stack, and it needs less
time and memory. Outside that domain it calls the original method. See `code/README.md` for how to enable it, the
supported domain and the regression tests.

## Results (NVIDIA GB10, Ultralytics 8.4.220, patch sha256 `d0a500d3ec1223e2…`)

| Check | Result | Details |
|---|---|---|
| Per-call equality, synthetic | 0 mismatches in 615 runs (CPU and CUDA, FP32 and AMP); 67 regression tests pass | `experiments/exactness/` |
| Per-call equality, COCO val2017 | 0 mismatches in 900 calls from real training, 16 settings (yolo26n/s/m-seg); 0 fallbacks | `experiments/coco/` |
| Per-call time, COCO | 2.00–4.16× faster than the original (median 3.17), 1.27–2.52× faster than the one-line fix #27435 (median 2.05) | `experiments/coco/` |
| End-to-end, COCO (3-epoch fine-tune) | identical metrics and checkpoint tensors | `experiments/coco/` |
| Per-call time and memory, synthetic | e.g. large objects 43.9 → 18.4 ms, small objects 33.1 → 6.0 ms (batch 8, AMP) | `experiments/synthetic-percall/` |
| 100-iteration training, synthetic | identical losses; lowest peak memory and s/it of the three arms | `experiments/rerun-final/` |

Known limits, also stated in the paper: without AMP the peak memory can exceed that of #27435 (by up to 6.4% on COCO,
13% on synthetic large objects); on very small problems a call can be up to 1.17× slower than #27435 (median per call);
all measurements of the final file come from one GPU model.

## Layout

| Path | Contents |
|---|---|
| `paper.pdf` | The paper |
| `code/` | The patch, its README and regression tests |
| `experiments/exactness/` | Per-call bit identity on cancellation-prone synthetic inputs, the chunking pitfall, GEMM row-count probe |
| `experiments/synthetic-percall/` | Per-call time and peak memory on synthetic workloads |
| `experiments/rerun-final/` | 100-iteration training and small-problem timing |
| `experiments/coco/` | COCO val2017: per-call equality, timing, training speed, end-to-end equality |
| `experiments/rtx5080-bench/` | RTX 5080 measurements for ultralytics PR #27495: routes, host syncs, per-call replay, training A/B (work in progress) |

Each experiment directory holds its scripts, raw results and tables. Only public data (COCO 2017, Ultralytics labels and
weights) and synthetic data are used.

## License

AGPL-3.0 (see `LICENSE`), the same license as Ultralytics, from whose `pair_overlaps` the patch is derived.
