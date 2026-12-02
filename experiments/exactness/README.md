# Per-call exactness on synthetic inputs

Experiments behind the paper's per-call equality claim (Sec. "Equality") and the pitfall (Sec. "A pitfall: chunking at
low memory tiers"). Every input is synthetic. The patch under test is `code/pair_overlaps_patch.py` with sha256 prefix
`d0a500d3ec1223e2`. The reference is the `pair_overlaps` installed with Ultralytics 8.4.220, whose `tal.py` is
byte-identical to 8.4.221–8.4.222.

## Scripts

| Script | What it checks |
|---|---|
| `scripts/suite.py` | Per-call bit identity, original vs. patch, over 29 settings on cancellation-prone inputs. Each case is also repeated with int64 indices forced. CPU: 29 × 3 seeds. CUDA adds FP32 and AMP × three memory tiers (normal, forced b=23, forced b≈25). `FLAT=1` instead runs a case whose ground-truth flat index exceeds 2^31. |
| `scripts/cancel_check.py` | The pitfall. Rebuilds the intermediate revision r5 from `historical/r5_tal.diff` and compares original, final patch and r5 on 5 settings. |
| `scripts/gemm_probe.py` | Row-count dependence of the logit product. The first m rows are computed with m rows and with 600 rows; the operands are identical. |
| `scripts/common.py` | Input generator, method runner (forces a memory tier by overriding `torch.cuda.mem_get_info`), bit-level diff. |
| `historical/r5_tal.diff` | The intermediate revision, as a diff against 8.4.220's `tal.py`. It let the free-memory tier shrink the logit-product chunk budget to 2^b. |
| `../../code/tests/test_edges.py` | Regression tests: the five counterexamples from the 2026-12-02 review, plus random cases that force each route. Includes BF16 boxes at a grid side of 256 and FP16 boxes at 2048. |

Comparisons are bitwise. Two results are equal only if dtype and shape match and the integer view of the two tensors
XORs to zero. "Cancellation-prone" means the second half of the mask coefficients repeats the first half and the
second half of the prototypes negates the first. Every logit is then rounding noise around zero, so mask signs expose
any change in the matrix product's rounding.

Run: `PY=<python> TREE=<dir containing the ultralytics package> ./run.sh` (see the header of `run.sh`).

## Results (NVIDIA GB10, PyTorch 2.14.1+cu130, 2026-12-02)

Raw JSON and logs are in `results/raw/`.

| Run | Runs | Mismatches (final patch) | Notes |
|---|---:|---:|---|
| suite, CPU | 87 | 0 | routes: plain dense 66, window 21 |
| suite, CUDA | 522 | 0 | routes: plain dense 234, row block 162 (all AMP), window 126 |
| suite, CUDA, flat index > 2^31 | 6 | 0 | window route |
| cancel_check, CPU | 15 | 0 | r5: 0 |
| cancel_check, CUDA | 90 | 0 | r5: 33 (normal tier 0, b=23: 15, b≈25: 18) |
| test_edges, CPU and CUDA | 67 each | 0 | 11 fail on the previous revision (66e8a0a8, CPU)* |

Every suite run also matched with int64 indices forced.

\* The previous revision has no domain check. For this count it was given two test hooks only: `_supported` returns
None, and the route constant is read from `_DENSE_PX`. Under automatic routing, the over-2^24-pixel review case takes
the window route in that revision, so it passes here; the review triggered it on the plain dense route.

GEMM probe, CUDA, logits of the first m rows computed with m rows vs. with 600 rows:

| m | FP32: elements differing / sign flips | FP16 (autocast): elements differing / sign flips |
|---:|---:|---:|
| 1 | 25,600 / 12,824 | 16,373 / 7,670 |
| 2 | 51,200 / 25,673 | 0 / 0 |
| 7 | 179,200 / 89,678 | 0 / 0 |
| 16 | 409,600 / 204,811 | 0 / 0 |
| 17 | 0 / 0 | 0 / 0 |
| 80 | 0 / 0 | 0 / 0 |

On the CPU, no row count changed any bit.

## Notes

- **Native JIT setting.** The CUDA runs (`run.sh`, and `test_edges.py --device cuda`) set `TORCH_DISABLE_NATIVE_JIT=1`.
  The test host's PyTorch build compiles one native kernel at run time and needs Python headers that the host lacks.
  Both arms run under the same setting. The COCO experiments (`../coco`) run without it.
- **The 613 runs reported earlier.** Those were from the previous revision. The 87 + 522 counts are the same; the
  flat-index case now has 6 runs (3 seeds × FP32/AMP) instead of the earlier 4.
- **r5 reproduction.** The 33-of-90 count reproduces the earlier report exactly. The training logs of the 14 patched
  runs of earlier revisions are not archived.
