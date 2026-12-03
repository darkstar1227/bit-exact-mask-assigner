## Benchmark of PR #27495 on NVIDIA GeForce RTX 5080 (20261203-060423)

- NVIDIA GeForce RTX 5080 (15.6 GiB), driver 615.71.09, torch 2.7.1+cu128 (CUDA 12.8), Python 3.11.18, Ubuntu 26.04.1 LTS
- main `d0a5f04158`, PR head `e50a0adc9d`, rec = sync-study prototype (PR file at a49c25ce7 + flags early, lazy_mem, rb_noitem, hoist2_rb, xfer2, no_unique)
- PR v3 `47ff300511` (arms/tal_v3.py; route labels from arms/tal_v3_routes.py)
- tal.py sha256: tal_main `24b72bb41ff0`, tal_pr `fb004eddf47f`, tal_pr_routes `384874519c53`, tal_rec `8fb7adb08e79`, tal_v3 `24844d82745b`, tal_v3_routes `f2ecfe9f7d7b`, tal_var `65ef01aa8996`
- GPU idle checks: 9, not idle: 0

Route-logging copy: strip test passed; outputs bit-identical to the plain PR file on 80 cases: True; PR == main on all: True; rec == main on all: True; routes over the check cases: {'rowblock': 35, 'mixed': 1, 'dense': 38, 'crop': 6}

PR v3: route-logging copy bit-identical to plain v3 on all cases: True; v3 == main on all: True; v3 routes: {'rowblock': 35, 'mixed': 1, 'dense': 38, 'crop': 6}; cases where v3's route differs from the PR's: none

### Per-call replay, AMP (32 captured training calls, 30 interleaved rounds)

ms = CUDA-event span of one call (median over calls of the per-call median / minimum); ret = host time until the call returns; wall = until the device is drained; x_main = main ms / arm ms (>1 is faster); peak = allocation increase during the call; equal = every timed call bit-identical to main. PR inputs: K 534..1839, npx [25600], work 1252497..7918790.

| arm | routes | ms_median | ms_min | ms_mean_of_min | ret_ms | wall_ms | x_main | peak_mib | peak_mib_max | equal |
|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 32 | 2.38 | 2.37 | 2.58 | 1.13 | 2.38 | 1.00 | 202.96 | 376.02 | yes |
| pr | rowblock 31; mixed 1 | 2.26 | 2.23 | 2.30 | 2.24 | 2.27 | 1.05 | 142.58 | 266.63 | yes |
| rec | rowblock_hoist2 30; rowblock_hoist2/rowblock_hoist2 1; rowblock_hoist2/dense 1 | 1.75 | 1.74 | 1.81 | 1.07 | 1.75 | 1.36 | 151.33 | 270.45 | yes |
| v3 | rowblock 31; mixed 1 | 1.75 | 1.73 | 1.81 | 1.08 | 1.75 | 1.36 | 151.33 | 270.45 | yes |

### Per-call replay, FP32 (32 captured training calls, 30 interleaved rounds)

ms = CUDA-event span of one call (median over calls of the per-call median / minimum); ret = host time until the call returns; wall = until the device is drained; x_main = main ms / arm ms (>1 is faster); peak = allocation increase during the call; equal = every timed call bit-identical to main. PR inputs: K 535..1839, npx [25600], work 1275386..7933833.

| arm | routes | ms_median | ms_min | ms_mean_of_min | ret_ms | wall_ms | x_main | peak_mib | peak_mib_max | equal |
|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 32 | 2.70 | 2.69 | 2.96 | 1.12 | 2.71 | 1.00 | 311.60 | 583.67 | yes |
| pr | dense 32 | 2.89 | 2.88 | 3.15 | 1.33 | 2.90 | 0.93 | 311.64 | 583.72 | yes |
| rec | dense 30; dense/dense 2 | 2.71 | 2.70 | 2.99 | 1.13 | 2.72 | 1.00 | 311.60 | 583.67 | yes |
| v3 | dense 32 | 2.71 | 2.69 | 2.99 | 1.13 | 2.71 | 1.00 | 311.60 | 583.67 | yes |

### Profiler split per call, AMP (16 calls, medians)

syncs = cudaStreamSynchronize per call (sync study on GB10: main 5, PR 14 AMP row-block / 6 FP32 dense, rec 5); sync_debug = synchronizing calls flagged by torch sync-debug mode; sync_wait = host time blocked in syncs; sync_ops = host time of ops that read device values (item, nonzero, unique, bincount, D2H copies); cpu_side = profiled host time minus sync_wait. Profiler overhead inflates host times.

| arm | routes | syncs | sync_debug | sync_wait_ms | sync_ops_ms | cpu_side_ms | gpu_kernel_ms | aten | launches | driver_launches | DtoH | HtoD_pageable | unclassified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 16 | 5.00 | 5.00 | 0.01 | 0.17 | 2.41 | 1.82 | 752.00 | 192.00 | 14.00 | 3.00 | 0.00 | - |
| pr | rowblock 16 | 14.00 | 14.00 | 0.47 | 0.67 | 3.13 | 1.29 | 987.00 | 236.00 | 9.00 | 11.00 | 1.00 | - |
| rec | rowblock_hoist2 15; rowblock_hoist2/rowblock_hoist2 1 | 5.00 | 5.00 | 0.01 | 0.17 | 2.30 | 1.23 | 575.00 | 185.00 | 9.00 | 3.00 | 0.00 | - |
| v3 | rowblock 16 | 5.00 | 5.00 | 0.01 | 0.17 | 2.32 | 1.23 | 581.00 | 185.00 | 9.00 | 3.00 | 0.00 | - |

<details><summary>Sync sites (first case)</summary>

```
main: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_main.py:463: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_main.py:469: n = torch.bincount(ub, minlength=self.bs); 1x tal_main.py:472: r, counts = order.argsort()[ub], n[order].tolist()
pr: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_pr.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_pr.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_pr.py:477: c = torch.minimum(c, pd_bboxes.new_tensor([mw, mh] * 2)); 1x tal_pr.py:482: counts = counts.tolist()  # one host transfer; 8x tal_pr.py:519: gj[:G], gj[G] = gt_masks[o[j]], 1
rec: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_rec.py:469: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_rec.py:478: n = torch.bincount(ub, minlength=self.bs); 1x tal_rec.py:521: counts = counts.tolist()  # one host transfer
v3: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_v3.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_v3.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_v3.py:485: counts = counts.tolist()  # one host transfer
```
</details>

### Profiler split per call, FP32 (16 calls, medians)

syncs = cudaStreamSynchronize per call (sync study on GB10: main 5, PR 14 AMP row-block / 6 FP32 dense, rec 5); sync_debug = synchronizing calls flagged by torch sync-debug mode; sync_wait = host time blocked in syncs; sync_ops = host time of ops that read device values (item, nonzero, unique, bincount, D2H copies); cpu_side = profiled host time minus sync_wait. Profiler overhead inflates host times.

| arm | routes | syncs | sync_debug | sync_wait_ms | sync_ops_ms | cpu_side_ms | gpu_kernel_ms | aten | launches | driver_launches | DtoH | HtoD_pageable | unclassified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 16 | 5.00 | 5.00 | 0.01 | 0.18 | 2.44 | 2.11 | 747.00 | 192.00 | 13.00 | 3.00 | 0.00 | - |
| pr | dense 16 | 6.00 | 6.00 | 0.01 | 0.18 | 2.77 | 2.14 | 831.00 | 215.00 | 13.00 | 3.00 | 1.00 | - |
| rec | dense 15; dense/dense 1 | 5.00 | 5.00 | 0.01 | 0.18 | 2.44 | 2.11 | 744.00 | 192.00 | 13.00 | 3.00 | 0.00 | - |
| v3 | dense 16 | 5.00 | 5.00 | 0.01 | 0.18 | 2.45 | 2.11 | 744.00 | 192.00 | 13.00 | 3.00 | 0.00 | - |

<details><summary>Sync sites (first case)</summary>

```
main: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_main.py:463: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_main.py:469: n = torch.bincount(ub, minlength=self.bs); 1x tal_main.py:472: r, counts = order.argsort()[ub], n[order].tolist()
pr: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_pr.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_pr.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_pr.py:477: c = torch.minimum(c, pd_bboxes.new_tensor([mw, mh] * 2)); 1x tal_pr.py:482: counts = counts.tolist()  # one host transfer
rec: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_rec.py:469: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_rec.py:478: n = torch.bincount(ub, minlength=self.bs); 1x tal_rec.py:521: counts = counts.tolist()  # one host transfer
v3: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_v3.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_v3.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_v3.py:485: counts = counts.tolist()  # one host transfer
```
</details>

### Synthetic per-call, AMP (9 workloads, 30 interleaved rounds)

case = kind,imgsz,batch (synth.gen, seed 0); ms = CUDA-event median / min of one call; <arm>_x = main median / arm median (>1 is faster); peak = allocation increase during the call (MiB); routes from the route-logging copies (pr, v3) and rec's TRACE; equal = every call of every arm bit-identical to main; K = anchor-gt pairs routed (PR record).

| case | K | rounds | routes | main_ms | pr_ms | rec_ms | v3_ms | pr_x | rec_x | v3_x | main_peak | pr_peak | rec_peak | v3_peak | equal | oom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small,640,8 | 6810 | 30 | pr crop; rec crop; v3 crop | 6.077 / 6.059 | 3.507 / 3.429 | 2.239 / 2.208 | 2.218 / 2.190 | 1.73 | 2.71 | 2.74 | 604.38 | 423.42 | 423.57 | 423.62 | yes | - |
| mixed,640,8 | 12480 | 30 | pr crop; rec crop; v3 crop | 8.979 / 8.961 | 5.601 / 5.518 | 3.429 / 3.405 | 3.408 / 3.380 | 1.60 | 2.62 | 2.63 | 714.38 | 522.68 | 522.96 | 523.06 | yes | - |
| tiny,640,8 | 66000 | 30 | pr crop; rec crop; v3 crop | 56.809 / 56.768 | 18.804 / 18.617 | 7.407 / 7.377 | 7.387 / 7.358 | 3.02 | 7.67 | 7.69 | 1429.41 | 927.41 | 928.98 | 929.49 | yes | - |
| few,640,8 | 480 | 30 | pr rowblock; rec rowblock_hoist2; v3 rowblock | 1.122 / 1.104 | 1.639 / 1.624 | 1.051 / 1.032 | 1.060 / 1.048 | 0.69 | 1.07 | 1.06 | 75.47 | 75.48 | 75.47 | 75.47 | yes | - |
| medium,640,8 | 1080 | 30 | pr rowblock; rec rowblock_hoist2; v3 rowblock | 1.514 / 1.507 | 1.834 / 1.815 | 1.275 / 1.263 | 1.275 / 1.264 | 0.83 | 1.19 | 1.19 | 110.77 | 110.81 | 110.77 | 110.77 | yes | - |
| large,640,8 | 9000 | 30 | pr rowblock; rec rowblock_hoist2/rowblock_hoist2/rowblock_hoist2; v3 rowblock | 7.797 / 7.777 | 5.898 / 5.875 | 5.611 / 5.596 | 5.608 / 5.590 | 1.32 | 1.39 | 1.39 | 779.15 | 577.26 | 552.43 | 552.43 | yes | - |
| huge,640,8 | 240 | 30 | pr dense; rec dense; v3 dense | 1.095 / 1.082 | 1.299 / 1.290 | 1.107 / 1.080 | 1.103 / 1.090 | 0.84 | 0.99 | 0.99 | 50.62 | 50.63 | 50.62 | 50.62 | yes | - |
| small,640,16 | 12840 | 30 | pr crop; rec crop; v3 crop | 10.397 / 10.371 | 5.171 / 5.073 | 3.010 / 2.987 | 2.987 / 2.968 | 2.01 | 3.45 | 3.48 | 730.86 | 519.26 | 519.55 | 519.65 | yes | - |
| large,640,16 | 16170 | 30 | pr rowblock; rec rowblock_hoist2/rowblock_hoist2/rowblock_hoist2/rowblock_hoist2; v3 rowblock | 13.607 / 13.591 | 9.856 / 9.827 | 9.335 / 9.318 | 9.338 / 9.319 | 1.38 | 1.46 | 1.46 | 796.65 | 594.63 | 581.59 | 581.59 | yes | - |

### Synthetic per-call, FP32 (9 workloads, 30 interleaved rounds)

case = kind,imgsz,batch (synth.gen, seed 0); ms = CUDA-event median / min of one call; <arm>_x = main median / arm median (>1 is faster); peak = allocation increase during the call (MiB); routes from the route-logging copies (pr, v3) and rec's TRACE; equal = every call of every arm bit-identical to main; K = anchor-gt pairs routed (PR record).

| case | K | rounds | routes | main_ms | pr_ms | rec_ms | v3_ms | pr_x | rec_x | v3_x | main_peak | pr_peak | rec_peak | v3_peak | equal | oom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small,640,8 | 6810 | 30 | pr crop; rec crop; v3 crop | 7.149 / 7.132 | 4.141 / 4.059 | 2.867 / 2.843 | 2.863 / 2.818 | 1.73 | 2.49 | 2.50 | 756.59 | 803.57 | 803.72 | 803.78 | yes | - |
| mixed,640,8 | 12480 | 30 | pr crop; rec crop; v3 crop | 10.749 / 10.712 | 6.718 / 6.611 | 4.484 / 4.428 | 4.455 / 4.398 | 1.60 | 2.40 | 2.41 | 944.23 | 977.11 | 977.40 | 977.49 | yes | - |
| tiny,640,8 | 66000 | 30 | pr crop; rec crop; v3 crop | 64.399 / 64.326 | 22.630 / 22.420 | 11.193 / 11.153 | 11.186 / 11.126 | 2.85 | 5.75 | 5.76 | 1832.92 | 1730.98 | 1732.92 | 1733.42 | yes | - |
| few,640,8 | 480 | 30 | pr dense; rec dense; v3 dense | 1.211 / 1.197 | 1.403 / 1.388 | 1.220 / 1.208 | 1.216 / 1.207 | 0.86 | 0.99 | 1.00 | 97.23 | 97.25 | 97.23 | 97.23 | yes | - |
| medium,640,8 | 1080 | 30 | pr dense; rec dense; v3 dense | 1.711 / 1.695 | 1.905 / 1.890 | 1.725 / 1.712 | 1.726 / 1.702 | 0.90 | 0.99 | 0.99 | 178.49 | 178.53 | 178.49 | 178.49 | yes | - |
| large,640,8 | 9000 | 30 | pr dense; rec dense/dense/dense; v3 dense | 9.321 / 9.279 | 9.522 / 9.484 | 9.465 / 9.431 | 9.463 / 9.424 | 0.98 | 0.98 | 0.98 | 1030.79 | 1031.13 | 1031.13 | 1031.13 | yes | - |
| huge,640,8 | 240 | 30 | pr dense; rec dense; v3 dense | 1.084 / 1.060 | 1.288 / 1.272 | 1.094 / 1.082 | 1.093 / 1.078 | 0.84 | 0.99 | 0.99 | 50.31 | 50.32 | 50.31 | 50.31 | yes | - |
| small,640,16 | 12840 | 30 | pr crop; rec crop; v3 crop | 12.330 / 12.281 | 6.375 / 6.272 | 4.176 / 4.115 | 4.153 / 4.090 | 1.93 | 2.95 | 2.97 | 956.48 | 971.66 | 971.95 | 972.05 | yes | - |
| large,640,16 | 16170 | 30 | pr dense; rec dense/dense/dense/dense; v3 dense | 16.260 / 16.220 | 16.468 / 16.402 | 16.416 / 16.360 | 16.420 / 16.356 | 0.99 | 0.99 | 0.99 | 1051.76 | 1052.38 | 1052.38 | 1052.38 | yes | - |

