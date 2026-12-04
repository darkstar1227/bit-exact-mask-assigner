# bit-exact-mask-assigner

Code and experiments for the paper "Faster Mask-Aware Label Assignment for YOLO Instance Segmentation without Changing
a Single Bit" (Hao-Ting Lee). The paper is in `paper.pdf`; the arXiv link will be added here.

`code/pair_overlaps_patch.py` is a single-file, drop-in replacement for
`ultralytics.utils.tal.SegTaskAlignedAssigner.pair_overlaps` (Ultralytics 8.4.209–8.4.226). Inside its supported
domain it returns the same tensor as upstream, bit for bit, on the same machine and software stack, and it needs less
time and memory. Outside that domain it calls the original method. See `code/README.md` for how to enable it, the
supported domain and the regression tests.

## Results (final file, patch sha256 `eb84ad6ce01aa76d…`)

Timing, memory and training on an RTX 5080 (torch 2.7.1+cu128); exactness on an NVIDIA GB10 (torch 2.14.1+cu130).
"Original" is Ultralytics 8.4.220, "#27435" is 8.4.220 with the one-line fix.

| Check | Result | Details |
|---|---|---|
| Per-call equality, synthetic (GB10) | 0 mismatches in 615 suite runs (CPU and CUDA, FP32 and AMP) and 1680 adversarial calls; 67 regression tests pass | `experiments/exactness-port-2026-12-04/` |
| Per-call equality, COCO val2017 (RTX 5080) | 0 mismatches on every call of 1-epoch training runs (yolo26n/s/m-seg) | `experiments/pass10-5080-2026-12-04/` |
| Per-call time, synthetic (RTX 5080, 640 px, batch 8, AMP) | large objects 5.6 ms vs 7.8 (#27435) and 12.8 (original); small objects 2.0 vs 6.1 and 9.9 | `experiments/pass10-5080-2026-12-04/` |
| Per-call time, replayed COCO calls (yolo26n-seg, 640 px, batch 8, AMP) | 1.88 ms vs 3.42 (#27435) and 5.33 (original) | `experiments/pass10-5080-2026-12-04/` |
| End-to-end, COCO (3-epoch fine-tune) | identical metrics and checkpoint tensors | `experiments/pass10-5080-2026-12-04/` |
| Host synchronizations | 5 per call on every route, as upstream | `experiments/pass10-5080-2026-12-04/coco/sync_counts.json` |
| Upstream PR #27495 (RTX 5080, SpaceNet 7 tiles) | per call 7.59 → 3.12 ms; identical outputs, losses and checkpoints | `experiments/rtx5080-bench/` |
| GEMM shape sensitivity | sources of the paper's mechanism table | `experiments/mechanism-2026-12-04/` |

Known limits, also stated in the paper: bit identity holds on the same machine and software stack, not across
machines; on very small problems a call can be slower than #27435 (at 224 px, batch 8, AMP: 1.175 times as long).
Earlier results for the previous file (`d0a500d3…`, GB10) remain in `experiments/exactness/`, `experiments/coco/`,
`experiments/synthetic-percall/` and `experiments/rerun-final/`.

## Layout

| Path | Contents |
|---|---|
| `paper.pdf` | The paper |
| `code/` | The patch, its README and regression tests |
| `experiments/exactness-port-2026-12-04/` | Exactness of the final file (GB10) |
| `experiments/pass10-5080-2026-12-04/` | Every paper measurement of the final file on the RTX 5080 |
| `experiments/mechanism-2026-12-04/` | GEMM shape sensitivity and workload size classes |
| `experiments/rerun-v3-2026-12-03/results/hashes/` | Accepted upstream source hashes per PyPI release |
| `experiments/exactness/` | Per-call bit identity on cancellation-prone synthetic inputs, the chunking pitfall, GEMM row-count probe |
| `experiments/synthetic-percall/` | Per-call time and peak memory on synthetic workloads |
| `experiments/rerun-final/` | 100-iteration training and small-problem timing |
| `experiments/coco/` | COCO val2017: per-call equality, timing, training speed, end-to-end equality |
| `experiments/rtx5080-bench/` | RTX 5080 measurements for ultralytics PR #27495: routes, host syncs, per-call replay, training A/B, peak memory per call, SpaceNet 7 |

Each experiment directory holds its scripts, raw results and tables. Only public data (COCO 2017, Ultralytics labels and
weights, SpaceNet 7) and synthetic data are used.

## License

AGPL-3.0 (see `LICENSE`), the same license as Ultralytics, from whose `pair_overlaps` the patch is derived.
