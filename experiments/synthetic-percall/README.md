# Synthetic per-call benchmark (paper Table `tab:percall`)

Per-call time and peak memory of `SegTaskAlignedAssigner.pair_overlaps` on synthetic inputs: the original method
(Ultralytics 8.4.220, `tal.py` sha256 `f4a1d6ef…`), the original with the one-line fix #27435 (`24b72bb4…`), and the
final patch `code/pair_overlaps_patch.py` (`d0a500d3ec1223e2`). Every input is synthetic.

- `scripts/bench.py`: workload generator (kinds small, large, medium, mixed, tiny, huge; same seeds and shapes as the
  earlier table), a bitwise check of each arm against the original, then timing. Time: minimum over interleaved rounds
  (CUDA events, arm order alternates, two warm-up rounds). Peak: increase of `max_memory_allocated` over the allocation
  before the call. Forced memory tiers override `torch.cuda.mem_get_info`.
- `scripts/queue.sh`: the configurations of the table. Run inside the COCO work directory (see `../coco/README.md`),
  through `../coco/scripts/run.sh base`.

## Results (NVIDIA GB10, PyTorch 2.14.1+cu130, 2026-12-02)

Raw JSON and logs: `results/raw/syn/`, queue log `results/raw/logs/syn.log`. All 32 rows passed the bitwise check, and
every input was inside the patch's supported domain (`supported` field). Apart from two idle processes of other users,
the GPU was not in use.

Time (ms) / peak (MiB), boolean ground-truth masks, normal memory tier unless marked:

| Workload | AMP | Original | #27435 | Final |
|---|---|---|---|---|
| large, 640, b8 | on | 43.9 / 1420 | 25.5 / 779 | 18.4 / 575 |
| large, 640, b16 | on | 80.5 / 1461 | 46.6 / 797 | 32.7 / 593 |
| large, 1280, b8 | on | 155.0 / 1879 | 91.4 / 1016 | 67.6 / 803 |
| large, 1280, b16 | on | 279.4 / 1942 | 163.8 / 1079 | 128.1 / 931 |
| large, 640, b8, b=25 | on | 43.8 / 1420 | 25.4 / 779 | 17.3 / 551 |
| large, 640, b8, b=23 | on | 43.9 / 1420 | 25.5 / 779 | 17.3 / 547 |
| small, 640, b8 | on | 33.1 / 1313 | 19.4 / 604 | 6.0 / 423 |
| small, 1280, b16 | on | 222.8 / 1458 | 132.2 / 791 | 26.8 / 573 |
| medium, 640, b8 | on | 7.0 / 393 | 4.5 / 111 | 3.4 / 110 |
| medium, 640, b32 | on | 24.1 / 1419 | 14.7 / 422 | 10.3 / 399 |
| medium, 640, b64 | on | 42.1 / 1427 | 25.7 / 778 | 18.4 / 645 |
| mixed, 640, b8 | on | 51.8 / 1286 | 30.1 / 714 | 13.7 / 521 |
| tiny, 640, b8 | on | 303.5 / 2438 | 179.2 / 1431 | 40.2 / 926 |
| huge, 640, b8 | on | 2.0 / 66 | 1.5 / 50 | 1.7 / 50 |
| large, 640, b8 | off | 48.9 / 1419 | 30.5 / 1030 | 30.6 / 1031 |
| large, 640, b16 | off | 88.9 / 1461 | 55.6 / 1051 | 55.7 / 1052 |
| large, 1280, b8 | off | 176.9 / 1879 | 110.2 / 1314 | 81.0 / 1424 |
| large, 1280, b16 | off | 314.1 / 1942 | 197.7 / 1378 | 151.2 / 1551 |
| small, 640, b8 | off | 37.0 / 1313 | 23.1 / 757 | 7.9 / 804 |
| small, 1280, b16 | off | 250.7 / 1458 | 160.0 / 1021 | 44.3 / 1031 |
| mixed, 640, b8 | off | 57.9 / 1287 | 36.0 / 943 | 16.8 / 975 |
| tiny, 640, b8 | off | 328.3 / 2436 | 212.9 / 1832 | 59.2 / 1730 |
| huge, 640, b8 | off | 2.0 / 66 | 1.6 / 49 | 1.8 / 49 |

The paper's table omits the b32, the AMP-off large 640/b16 and 1280/b8 rows, the `huge` rows at b32/b64 and the
forced tiers without AMP (all in the JSON). Peak memory matches the earlier table (previous revision) in every row
that table had; times are lower because the earlier table was measured while the GPU was shared.
