## Benchmark of PR #27495 on NVIDIA GeForce RTX 5080 (20261203-062447)

- NVIDIA GeForce RTX 5080 (15.6 GiB), driver 615.71.09, torch 2.7.1+cu128 (CUDA 12.8), Python 3.11.18, Ubuntu 26.04.1 LTS
- main `d0a5f04158`, PR head `e50a0adc9d`, rec = sync-study prototype (PR file at a49c25ce7 + flags early, lazy_mem, rb_noitem, hoist2_rb, xfer2, no_unique)
- orig `abbb1d5f6c` = upstream tal.py before the #27435 merge (= v8.4.220's, the paper's 'original' arm), run in the main tree; differs from main by the #27435 line only
- PR v3 `47ff300511` (arms/tal_v3.py; route labels from arms/tal_v3_routes.py)
- tal.py sha256: tal_main `24b72bb41ff0`, tal_orig `f4a1d6efc122`, tal_pr `fb004eddf47f`, tal_pr_routes `384874519c53`, tal_rec `8fb7adb08e79`, tal_v3 `24844d82745b`, tal_v3_routes `f2ecfe9f7d7b`, tal_var `65ef01aa8996`
- GPU idle checks: 27, not idle: 0

Route-logging copy: strip test passed; outputs bit-identical to the plain PR file on 80 cases: True; PR == main on all: True; rec == main on all: True; routes over the check cases: {'rowblock': 35, 'mixed': 1, 'dense': 38, 'crop': 6}

orig (pre-#27435) == main on all 80 check cases: **True**

PR v3: route-logging copy bit-identical to plain v3 on all cases: True; v3 == main on all: True; v3 routes: {'rowblock': 35, 'mixed': 1, 'dense': 38, 'crop': 6}; cases where v3's route differs from the PR's: none

### Per-call replay, AMP (32 captured training calls, 30 interleaved rounds)

ms = CUDA-event span of one call (median over calls of the per-call median / minimum); ret = host time until the call returns; wall = until the device is drained; x_main = main ms / arm ms (>1 is faster); x_orig = orig (pre-#27435) ms / arm ms; peak = allocation increase during the call; equal = every timed call bit-identical to main. PR inputs: K 534..1839, npx [25600], work 1252497..7918790.

| arm | routes | ms_median | ms_min | ms_mean_of_min | ret_ms | wall_ms | x_main | x_orig | peak_mib | peak_mib_max | equal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 32 | 2.38 | 2.37 | 2.58 | 1.14 | 2.39 | 1.00 | 1.49 | 202.96 | 376.02 | yes |
| orig | dense 32 | 3.55 | 3.53 | 3.88 | 1.14 | 3.56 | 0.67 | 1.00 | 686.55 | 1282.92 | yes |
| pr | rowblock 31; mixed 1 | 2.26 | 2.23 | 2.31 | 2.25 | 2.27 | 1.05 | 1.57 | 142.58 | 266.63 | yes |
| rec | rowblock_hoist2 30; rowblock_hoist2/rowblock_hoist2 1; rowblock_hoist2/dense 1 | 1.75 | 1.73 | 1.81 | 1.07 | 1.75 | 1.36 | 2.03 | 151.33 | 270.45 | yes |
| v3 | rowblock 31; mixed 1 | 1.75 | 1.74 | 1.81 | 1.08 | 1.76 | 1.36 | 2.03 | 151.33 | 270.45 | yes |

### Per-call replay, FP32 (32 captured training calls, 30 interleaved rounds)

ms = CUDA-event span of one call (median over calls of the per-call median / minimum); ret = host time until the call returns; wall = until the device is drained; x_main = main ms / arm ms (>1 is faster); x_orig = orig (pre-#27435) ms / arm ms; peak = allocation increase during the call; equal = every timed call bit-identical to main. PR inputs: K 535..1839, npx [25600], work 1275386..7933833.

| arm | routes | ms_median | ms_min | ms_mean_of_min | ret_ms | wall_ms | x_main | x_orig | peak_mib | peak_mib_max | equal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 32 | 2.70 | 2.69 | 2.96 | 1.12 | 2.70 | 1.00 | 1.43 | 311.60 | 583.67 | yes |
| orig | dense 32 | 3.87 | 3.85 | 4.26 | 1.12 | 3.87 | 0.70 | 1.00 | 686.44 | 1285.73 | yes |
| pr | dense 32 | 2.89 | 2.88 | 3.15 | 1.32 | 2.90 | 0.93 | 1.34 | 311.64 | 583.72 | yes |
| rec | dense 30; dense/dense 2 | 2.71 | 2.70 | 2.99 | 1.13 | 2.72 | 1.00 | 1.43 | 311.60 | 583.67 | yes |
| v3 | dense 32 | 2.71 | 2.69 | 2.99 | 1.13 | 2.71 | 1.00 | 1.43 | 311.60 | 583.67 | yes |

### Profiler split per call, AMP (16 calls, medians)

syncs = cudaStreamSynchronize per call (sync study on GB10: main 5, PR 14 AMP row-block / 6 FP32 dense, rec 5); sync_debug = synchronizing calls flagged by torch sync-debug mode; sync_wait = host time blocked in syncs; sync_ops = host time of ops that read device values (item, nonzero, unique, bincount, D2H copies); cpu_side = profiled host time minus sync_wait. Profiler overhead inflates host times.

| arm | routes | syncs | sync_debug | sync_wait_ms | sync_ops_ms | cpu_side_ms | gpu_kernel_ms | aten | launches | driver_launches | DtoH | HtoD_pageable | unclassified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 16 | 5.00 | 5.00 | 0.01 | 0.17 | 2.38 | 1.82 | 752.00 | 192.00 | 14.00 | 3.00 | 0.00 | - |
| orig | dense 16 | 5.00 | 5.00 | 0.01 | 0.17 | 2.38 | 2.88 | 756.00 | 193.00 | 14.00 | 3.00 | 0.00 | - |
| pr | rowblock 16 | 14.00 | 14.00 | 0.47 | 0.68 | 3.08 | 1.29 | 987.00 | 236.00 | 9.00 | 11.00 | 1.00 | - |
| rec | rowblock_hoist2 15; rowblock_hoist2/rowblock_hoist2 1 | 5.00 | 5.00 | 0.01 | 0.17 | 2.29 | 1.24 | 575.00 | 185.00 | 9.00 | 3.00 | 0.00 | - |
| v3 | rowblock 16 | 5.00 | 5.00 | 0.01 | 0.17 | 2.26 | 1.24 | 581.00 | 185.00 | 9.00 | 3.00 | 0.00 | - |

<details><summary>Sync sites (first case)</summary>

```
main: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_main.py:463: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_main.py:469: n = torch.bincount(ub, minlength=self.bs); 1x tal_main.py:472: r, counts = order.argsort()[ub], n[order].tolist()
orig: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_orig.py:463: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_orig.py:469: n = torch.bincount(ub, minlength=self.bs); 1x tal_orig.py:472: r, counts = order.argsort()[ub], n[order].tolist()
pr: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_pr.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_pr.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_pr.py:477: c = torch.minimum(c, pd_bboxes.new_tensor([mw, mh] * 2)); 1x tal_pr.py:482: counts = counts.tolist()  # one host transfer; 8x tal_pr.py:519: gj[:G], gj[G] = gt_masks[o[j]], 1
rec: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_rec.py:469: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_rec.py:478: n = torch.bincount(ub, minlength=self.bs); 1x tal_rec.py:521: counts = counts.tolist()  # one host transfer
v3: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_v3.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_v3.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_v3.py:485: counts = counts.tolist()  # one host transfer
```
</details>

### Profiler split per call, FP32 (16 calls, medians)

syncs = cudaStreamSynchronize per call (sync study on GB10: main 5, PR 14 AMP row-block / 6 FP32 dense, rec 5); sync_debug = synchronizing calls flagged by torch sync-debug mode; sync_wait = host time blocked in syncs; sync_ops = host time of ops that read device values (item, nonzero, unique, bincount, D2H copies); cpu_side = profiled host time minus sync_wait. Profiler overhead inflates host times.

| arm | routes | syncs | sync_debug | sync_wait_ms | sync_ops_ms | cpu_side_ms | gpu_kernel_ms | aten | launches | driver_launches | DtoH | HtoD_pageable | unclassified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 16 | 5.00 | 5.00 | 0.01 | 0.18 | 2.46 | 2.10 | 747.00 | 192.00 | 13.00 | 3.00 | 0.00 | - |
| orig | dense 16 | 5.00 | 5.00 | 0.01 | 0.17 | 2.38 | 3.17 | 751.00 | 193.00 | 13.00 | 3.00 | 0.00 | - |
| pr | dense 16 | 6.00 | 6.00 | 0.01 | 0.17 | 2.71 | 2.14 | 831.00 | 215.00 | 13.00 | 3.00 | 1.00 | - |
| rec | dense 15; dense/dense 1 | 5.00 | 5.00 | 0.01 | 0.17 | 2.40 | 2.11 | 744.00 | 192.00 | 13.00 | 3.00 | 0.00 | - |
| v3 | dense 16 | 5.00 | 5.00 | 0.01 | 0.18 | 2.39 | 2.10 | 744.00 | 192.00 | 13.00 | 3.00 | 0.00 | - |

<details><summary>Sync sites (first case)</summary>

```
main: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_main.py:463: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_main.py:469: n = torch.bincount(ub, minlength=self.bs); 1x tal_main.py:472: r, counts = order.argsort()[ub], n[order].tolist()
orig: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_orig.py:463: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_orig.py:469: n = torch.bincount(ub, minlength=self.bs); 1x tal_orig.py:472: r, counts = order.argsort()[ub], n[order].tolist()
pr: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_pr.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_pr.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_pr.py:477: c = torch.minimum(c, pd_bboxes.new_tensor([mw, mh] * 2)); 1x tal_pr.py:482: counts = counts.tolist()  # one host transfer
rec: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_rec.py:469: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_rec.py:478: n = torch.bincount(ub, minlength=self.bs); 1x tal_rec.py:521: counts = counts.tolist()  # one host transfer
v3: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_v3.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_v3.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_v3.py:485: counts = counts.tolist()  # one host transfer
```
</details>

### Synthetic per-call, AMP (9 workloads, 30 interleaved rounds)

case = kind,imgsz,batch (synth.gen, seed 0); ms = CUDA-event median / min of one call; <arm>_x = main median / arm median (>1 is faster); <arm>_xo = orig (pre-#27435) median / arm median; peak = allocation increase during the call (MiB); routes from the route-logging copies (pr, v3) and rec's TRACE; equal = every call of every arm bit-identical to main; K = anchor-gt pairs routed (PR record).

| case | K | rounds | routes | main_ms | orig_ms | pr_ms | rec_ms | v3_ms | orig_x | pr_x | rec_x | v3_x | main_xo | pr_xo | rec_xo | v3_xo | main_peak | orig_peak | pr_peak | rec_peak | v3_peak | equal | oom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small,640,8 | 6810 | 30 | orig dense; pr crop; rec crop; v3 crop | 6.067 / 6.050 | 9.878 / 9.847 | 3.481 / 3.418 | 2.227 / 2.194 | 2.207 / 2.175 | 0.61 | 1.74 | 2.72 | 2.75 | 1.63 | 2.84 | 4.44 | 4.48 | 604.38 | 1313.17 | 423.42 | 423.57 | 423.62 | yes | - |
| mixed,640,8 | 12480 | 30 | orig dense; pr crop; rec crop; v3 crop | 8.977 / 8.964 | 14.994 / 14.969 | 5.637 / 5.542 | 3.427 / 3.404 | 3.404 / 3.375 | 0.60 | 1.59 | 2.62 | 2.64 | 1.67 | 2.66 | 4.38 | 4.40 | 714.38 | 1285.70 | 522.68 | 522.96 | 523.06 | yes | - |
| tiny,640,8 | 66000 | 30 | orig dense; pr crop; rec crop; v3 crop | 56.828 / 56.783 | 88.987 / 88.918 | 18.868 / 18.542 | 7.428 / 7.391 | 7.396 / 7.364 | 0.64 | 3.01 | 7.65 | 7.68 | 1.57 | 4.72 | 11.98 | 12.03 | 1429.41 | 2437.23 | 927.41 | 928.98 | 929.49 | yes | - |
| few,640,8 | 480 | 30 | orig dense; pr rowblock; rec rowblock_hoist2; v3 rowblock | 1.109 / 1.095 | 1.410 / 1.400 | 1.622 / 1.612 | 1.038 / 1.025 | 1.054 / 1.040 | 0.79 | 0.68 | 1.07 | 1.05 | 1.27 | 0.87 | 1.36 | 1.34 | 75.47 | 196.31 | 75.48 | 75.47 | 75.47 | yes | - |
| medium,640,8 | 1080 | 30 | orig dense; pr rowblock; rec rowblock_hoist2; v3 rowblock | 1.516 / 1.497 | 2.194 / 2.185 | 1.828 / 1.811 | 1.271 / 1.262 | 1.271 / 1.260 | 0.69 | 0.83 | 1.19 | 1.19 | 1.45 | 1.20 | 1.73 | 1.73 | 110.77 | 392.57 | 110.81 | 110.77 | 110.77 | yes | - |
| large,640,8 | 9000 | 30 | orig dense; pr rowblock; rec rowblock_hoist2/rowblock_hoist2/rowblock_hoist2; v3 rowblock | 7.792 / 7.779 | 12.818 / 12.792 | 5.897 / 5.867 | 5.603 / 5.581 | 5.607 / 5.589 | 0.61 | 1.32 | 1.39 | 1.39 | 1.65 | 2.17 | 2.29 | 2.29 | 779.15 | 1419.58 | 577.26 | 552.43 | 552.43 | yes | - |
| huge,640,8 | 240 | 30 | orig dense; pr dense; rec dense; v3 dense | 1.089 / 1.075 | 1.094 / 1.072 | 1.298 / 1.284 | 1.103 / 1.090 | 1.101 / 1.084 | 1.00 | 0.84 | 0.99 | 0.99 | 1.00 | 0.84 | 0.99 | 0.99 | 50.62 | 65.63 | 50.63 | 50.62 | 50.62 | yes | - |
| small,640,16 | 12840 | 30 | orig dense; pr crop; rec crop; v3 crop | 10.396 / 10.382 | 17.322 / 17.284 | 5.150 / 5.070 | 3.006 / 2.977 | 2.985 / 2.959 | 0.60 | 2.02 | 3.46 | 3.48 | 1.67 | 3.36 | 5.76 | 5.80 | 730.86 | 1326.16 | 519.26 | 519.55 | 519.65 | yes | - |
| large,640,16 | 16170 | 30 | orig dense; pr rowblock; rec rowblock_hoist2/rowblock_hoist2/rowblock_hoist2/rowblock_hoist2; v3 rowblock | 13.610 / 13.587 | 22.852 / 22.834 | 9.849 / 9.825 | 9.333 / 9.312 | 9.338 / 9.323 | 0.60 | 1.38 | 1.46 | 1.46 | 1.68 | 2.32 | 2.45 | 2.45 | 796.65 | 1461.50 | 594.63 | 581.59 | 581.59 | yes | - |

### Synthetic per-call, FP32 (9 workloads, 30 interleaved rounds)

case = kind,imgsz,batch (synth.gen, seed 0); ms = CUDA-event median / min of one call; <arm>_x = main median / arm median (>1 is faster); <arm>_xo = orig (pre-#27435) median / arm median; peak = allocation increase during the call (MiB); routes from the route-logging copies (pr, v3) and rec's TRACE; equal = every call of every arm bit-identical to main; K = anchor-gt pairs routed (PR record).

| case | K | rounds | routes | main_ms | orig_ms | pr_ms | rec_ms | v3_ms | orig_x | pr_x | rec_x | v3_x | main_xo | pr_xo | rec_xo | v3_xo | main_peak | orig_peak | pr_peak | rec_peak | v3_peak | equal | oom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small,640,8 | 6810 | 30 | orig dense; pr crop; rec crop; v3 crop | 7.159 / 7.142 | 10.968 / 10.947 | 4.141 / 4.083 | 2.872 / 2.848 | 2.854 / 2.829 | 0.65 | 1.73 | 2.49 | 2.51 | 1.53 | 2.65 | 3.82 | 3.84 | 756.59 | 1313.04 | 803.57 | 803.72 | 803.78 | yes | - |
| mixed,640,8 | 12480 | 30 | orig dense; pr crop; rec crop; v3 crop | 10.744 / 10.727 | 16.759 / 16.728 | 6.636 / 6.551 | 4.448 / 4.426 | 4.429 / 4.407 | 0.64 | 1.62 | 2.42 | 2.43 | 1.56 | 2.53 | 3.77 | 3.78 | 944.23 | 1287.03 | 977.11 | 977.40 | 977.49 | yes | - |
| tiny,640,8 | 66000 | 30 | orig dense; pr crop; rec crop; v3 crop | 64.384 / 64.346 | 96.536 / 96.477 | 22.606 / 22.336 | 11.167 / 11.131 | 11.153 / 11.129 | 0.67 | 2.85 | 5.77 | 5.77 | 1.50 | 4.27 | 8.64 | 8.66 | 1832.92 | 2437.23 | 1730.98 | 1732.92 | 1733.42 | yes | - |
| few,640,8 | 480 | 30 | orig dense; pr dense; rec dense; v3 dense | 1.215 / 1.204 | 1.538 / 1.528 | 1.407 / 1.394 | 1.224 / 1.215 | 1.228 / 1.217 | 0.79 | 0.86 | 0.99 | 0.99 | 1.27 | 1.09 | 1.26 | 1.25 | 97.23 | 195.47 | 97.25 | 97.23 | 97.23 | yes | - |
| medium,640,8 | 1080 | 30 | orig dense; pr dense; rec dense; v3 dense | 1.726 / 1.711 | 2.414 / 2.403 | 1.918 / 1.903 | 1.740 / 1.720 | 1.736 / 1.719 | 0.71 | 0.90 | 0.99 | 0.99 | 1.40 | 1.26 | 1.39 | 1.39 | 178.49 | 392.57 | 178.53 | 178.49 | 178.49 | yes | - |
| large,640,8 | 9000 | 30 | orig dense; pr dense; rec dense/dense/dense; v3 dense | 9.306 / 9.283 | 14.329 / 14.297 | 9.506 / 9.474 | 9.445 / 9.422 | 9.444 / 9.421 | 0.65 | 0.98 | 0.99 | 0.99 | 1.54 | 1.51 | 1.52 | 1.52 | 1030.79 | 1418.96 | 1031.13 | 1031.13 | 1031.13 | yes | - |
| huge,640,8 | 240 | 30 | orig dense; pr dense; rec dense; v3 dense | 1.100 / 1.072 | 1.102 / 1.086 | 1.308 / 1.289 | 1.112 / 1.088 | 1.109 / 1.083 | 1.00 | 0.84 | 0.99 | 0.99 | 1.00 | 0.84 | 0.99 | 0.99 | 50.31 | 65.16 | 50.32 | 50.31 | 50.31 | yes | - |
| small,640,16 | 12840 | 30 | orig dense; pr crop; rec crop; v3 crop | 12.324 / 12.306 | 19.240 / 19.212 | 6.299 / 6.188 | 4.142 / 4.112 | 4.115 / 4.097 | 0.64 | 1.96 | 2.98 | 2.99 | 1.56 | 3.05 | 4.65 | 4.68 | 956.48 | 1326.16 | 971.66 | 971.95 | 972.05 | yes | - |
| large,640,16 | 16170 | 30 | orig dense; pr dense; rec dense/dense/dense/dense; v3 dense | 16.232 / 16.219 | 25.479 / 25.454 | 16.427 / 16.405 | 16.376 / 16.350 | 16.374 / 16.361 | 0.64 | 0.99 | 0.99 | 0.99 | 1.57 | 1.55 | 1.56 | 1.56 | 1051.76 | 1461.50 | 1052.38 | 1052.38 | 1052.38 | yes | - |

### Training A/B (YOLO().train, the `yolo segment train` path)

s/it = median time between consecutive batch starts after the warm-up iterations (per run; s_it_median = median over repeats), 4 decimals; x_main / x_orig = main / orig (pre-#27435) s_it_median over the arm's (>1 is faster); memory = torch peak allocated / reserved over training epochs (the nvidia-smi peak is not in this table, see below); call_ms = median CUDA-event time of one pair_overlaps call in timed training iterations; call_ms_per_it = summed pair_overlaps time per iteration; mAP = final validation of the run.

| arm | amp | repeats | s_it_median | s_it_runs | x_main | x_orig | timed_it | torch_alloc_mib | torch_reserved_mib | call_ms | call_ms_per_it | mask_map | box_map | shared |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| orig | 1 | 3 | 0.0477 | 0.0477; 0.0477; 0.0478 | 0.95 | 1.00 | 65 | 3326.65 | 9792.00 | 3.93 | 8.44 | 0.43 | 0.50 | no |
| main | 1 | 3 | 0.0452 | 0.0449; 0.0452; 0.0456 | 1.00 | 1.06 | 65 | 2368.34 | 3454.00 | 2.76 | 5.94 | 0.43 | 0.50 | no |
| v3 | 1 | 3 | 0.0441 | 0.0444; 0.0436; 0.0441 | 1.03 | 1.08 | 65 | 2246.93 | 3428.00 | 2.17 | 4.56 | 0.43 | 0.50 | no |
| orig | 0 | 3 | 0.0564 | 0.0568; 0.0563; 0.0564 | 0.96 | 1.00 | 65 | 4538.02 | 10208.00 | 4.25 | 9.17 | 0.43 | 0.50 | no |
| main | 0 | 3 | 0.0544 | 0.0545; 0.0544; 0.0542 | 1.00 | 1.04 | 65 | 3833.32 | 6768.00 | 3.08 | 6.65 | 0.43 | 0.50 | no |
| v3 | 0 | 3 | 0.0542 | 0.0542; 0.0541; 0.0542 | 1.00 | 1.04 | 65 | 3857.30 | 6796.00 | 3.05 | 6.60 | 0.43 | 0.50 | no |

### nvidia-smi process peak per run (NOT comparable across arms)

Polled every 0.5 s. The values are bimodal across repeats of the same arm (e.g. main AMP 0 r1 vs r2) and follow how many poller samples landed on a short peak, so a median or an arm-to-arm difference of this column says nothing about the arms. Use torch_alloc_mib / torch_reserved_mib above.

| arm | amp | smi_peak_mib_per_run |
|---|---|---|
| orig | 1 | r1 5168; r2 5166; r3 5168 |
| main | 1 | r1 3872; r2 3844; r3 3000 |
| v3 | 1 | r1 3850; r2 3850; r3 3880 |
| orig | 0 | r1 10622; r2 10622; r3 10138 |
| main | 0 | r1 5078; r2 5078; r3 7184 |
| v3 | 0 | r1 7212; r2 5078; r3 5078 |

### Training identity against main (run 1 of the same AMP setting)

Same-arm repeats (main_r2, main_r3) give the determinism floor: if they already differ, a cross-arm difference is ordinary nondeterminism; the per-call replay above is the authoritative bit-identity test. pr_routes label runs use the route-logging PR copy.

| run | vs | warmup_calls_bit_equal | results_csv_losses_equal | last_pt_equal |
|---|---|---|---|---|
| main_amp1_r2 | main_amp1_r1 | 20/20 | yes | yes |
| main_amp1_r3 | main_amp1_r1 | 20/20 | yes | yes |
| orig_amp1_r1 | main_amp1_r1 | 20/20 | yes | yes |
| orig_amp1_r2 | main_amp1_r1 | 20/20 | yes | yes |
| orig_amp1_r3 | main_amp1_r1 | 20/20 | yes | yes |
| v3_amp1_r1 | main_amp1_r1 | 20/20 | yes | yes |
| v3_amp1_r2 | main_amp1_r1 | 20/20 | yes | yes |
| v3_amp1_r3 | main_amp1_r1 | 20/20 | yes | yes |
| main_amp0_r2 | main_amp0_r1 | 20/20 | yes | yes |
| main_amp0_r3 | main_amp0_r1 | 20/20 | yes | yes |
| orig_amp0_r1 | main_amp0_r1 | 20/20 | yes | yes |
| orig_amp0_r2 | main_amp0_r1 | 20/20 | yes | yes |
| orig_amp0_r3 | main_amp0_r1 | 20/20 | yes | yes |
| v3_amp0_r1 | main_amp0_r1 | 20/20 | yes | yes |
| v3_amp0_r2 | main_amp0_r1 | 20/20 | yes | yes |
| v3_amp0_r3 | main_amp0_r1 | 20/20 | yes | yes |

