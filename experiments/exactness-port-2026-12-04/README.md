# Exactness of the ported final file (2026-12-04)

`code/pair_overlaps_patch.py` sha256 prefix `eb84ad6ce01aa76d`: the algorithm of PR #27495 commit 5651bdbf2 ported into the patch
file (dense up to `3 << 23` anchor pixels or when the windows cover more than a quarter of them; FP16 row blocks with
<= 64 gts; crop runs planned on the device, run size `2**(bits-5)`; 5 host syncs). Run on an NVIDIA GB10 (,
torch 2.14.1+cu130) against the Ultralytics 8.4.226 tree (post-#27435 `tal.py`), with the repository's scripts from
`experiments/exactness/scripts` and `code/tests/test_edges.py`; launcher `run_port.sh`, console `run_port.out`.

| Check | Runs | Mismatches |
|---|---:|---:|
| test_edges CPU / CUDA (`logs/`) | 67 / 67 | 0 / 0 |
| suite CPU (int32 and forced int64 each run) | 87 | 0 |
| suite CUDA (FP32 + AMP x 3 tiers x 3 seeds) | 522 | 0 (routes: 288 plain dense, 126 row block, 108 window) |
| suite flat (gt flat index > 2**31) | 6 | 0 |
| non-bool masks CPU (control f8a49251 differs, as expected) | 36 | 0 |
| non-bool masks CUDA, bit section | 72 | 0 |

`nonbinary_cuda` exits rc=1 after its bit section: its memory-probe section (16 x 1000 selected anchors) trips a
device-side index assert inside the original upstream method (`tal.py` line 463), before the patch is called. The
2026-12-03 run of the previous file failed identically; it is a defect of that probe's inputs, not of the patch.
The memory comparison of that probe is therefore not available from this run.
