# Sources for Table tab:mechanism and the workload size classes (2026-12-04, GB10)

Regenerated so that every value of the table has an archived source.
NVIDIA GB10, torch 2.14.1+cu130 (CUDA 13.0), FP32 matmul precision highest. Scripts in `scripts/`, outputs in
`results/` (json + log). `scripts/common.py` is a copy of `experiments/exactness/scripts/common.py` (bit diff).

## GEMM shape sensitivity (`gemm_shape_probe.py` → `results/gemm_shape.json`)

coef (8, m, 32) @ proto (8, 32, 25600), standard normal operands. Top: one input, m = 80.

| change | FP16 (autocast) | FP32 |
|---|---|---|
| batch count (one image at a time; two halves) | 0 elements differ | 0 |
| row count m (first m rows with m rows vs with 80, m = 1..79) | only m = 1 differs | m = 1..16 differ, m >= 17 equal |
| 13 zero rows appended; row permutation | 0 | 0 |
| n = npx - 1 columns | 4,348 of 16,383,360 elements differ (8,705 bits) | 0 |
| column slice 5000:9001 alone | 713 of 2,560,640 elements differ (1,438 bits) | 0 |
| column sweep (n in a list from 1 to 25599) | differ at 511, 513, 1023, 1025, 4095, 4097, 25599 | only n = 1 differs |

Bottom: 300 random inputs (seeds 1..300, B = 8), first m rows computed with m rows vs with 40 rows.

| comparison | elements | elements differ | bits differ | sign flips | inputs differing |
|---|---|---|---|---|---|
| FP16, m = 1 vs 40 | 61,440,000 | 31,558 | 64,551 | 1 | 300 |
| FP32, m = 1 vs 40 | 61,440,000 | 42,828,566 | 98,342,331 | 2 | 300 |
| FP32, m = 4 vs 40 | 245,760,000 | 171,281,390 | 393,288,174 | 2 | 300 |
| FP32, m = 7 vs 40 | 430,080,000 | 299,774,207 | 688,292,824 | 6 | 300 |

Against the draft: the row-count boundaries, batch, zero-row, permutation and FP32 column results agree, and so do
the FP32 element counts (42.8M / 171.3M / 299.8M). Different: the draft's "Bits differ" column held element counts;
FP16 m = 1 is 31,558 (draft 31,129); sign flips FP16 m = 1 is 1 and FP32 m = 1 is 2 (draft 2 and 1); FP16 column
counts are 4,348 / 713 (draft 16,031 / 2,472).

## Workload size classes (`workload_areas.py` → `results/workload_areas.json`)

Generator copied from the pass-10 `bench.py`; 640 px, batch 8, seeds 0..9; area = grid mask pixels x 16.

| kind | instances | small / medium / large % |
|---|---|---|
| small | 2,108 | 65.9 / 34.1 / 0.0 |
| large | 2,617 | 0.0 / 5.3 / 94.7 |
| medium | 320 | 0.0 / 2.8 / 97.2 |
| mixed | 4,160 | 96.2 / 0.0 / 3.8 (the 50 small objects per image: all small) |
| tiny | 26,400 | 100 / 0 / 0 |
| huge | 80 | 0 / 0 / 100 |
