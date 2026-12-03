## Benchmark of PR #27495 on NVIDIA GeForce RTX 5080 (20261203-053052)

- NVIDIA GeForce RTX 5080 (15.6 GiB), driver 615.71.09, torch 2.7.1+cu128 (CUDA 12.8), Python 3.11.18, Ubuntu 26.04.1 LTS
- main `d0a5f04158`, PR head `e50a0adc9d`, rec = sync-study prototype (PR file at a49c25ce7 + flags early, lazy_mem, rb_noitem, hoist2_rb, xfer2, no_unique)
- tal.py sha256: tal_main `24b72bb41ff0`, tal_pr `fb004eddf47f`, tal_pr_routes `384874519c53`, tal_rec `8fb7adb08e79`, tal_var `65ef01aa8996`
- GPU idle checks: 27, not idle: 0

Route-logging copy: strip test passed; outputs bit-identical to the plain PR file on 80 cases: True; PR == main on all: True; rec == main on all: True; routes over the check cases: {'rowblock': 35, 'mixed': 1, 'dense': 38, 'crop': 6}

### Per-call replay, AMP (32 captured training calls, 30 interleaved rounds)

ms = CUDA-event span of one call (median over calls of the per-call median / minimum); ret = host time until the call returns; wall = until the device is drained; x_main = main ms / arm ms (>1 is faster); peak = allocation increase during the call; equal = every timed call bit-identical to main. PR inputs: K 534..1839, npx [25600], work 1252497..7918790.

| arm | routes | ms_median | ms_min | ms_mean_of_min | ret_ms | wall_ms | x_main | peak_mib | peak_mib_max | equal |
|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 32 | 2.38 | 2.37 | 2.58 | 1.13 | 2.39 | 1.00 | 202.96 | 376.02 | yes |
| pr | rowblock 31; mixed 1 | 2.26 | 2.23 | 2.30 | 2.24 | 2.27 | 1.06 | 142.58 | 266.63 | yes |
| rec | rowblock_hoist2 30; rowblock_hoist2/rowblock_hoist2 1; rowblock_hoist2/dense 1 | 1.75 | 1.74 | 1.81 | 1.07 | 1.76 | 1.36 | 151.33 | 270.45 | yes |

### Per-call replay, FP32 (32 captured training calls, 30 interleaved rounds)

ms = CUDA-event span of one call (median over calls of the per-call median / minimum); ret = host time until the call returns; wall = until the device is drained; x_main = main ms / arm ms (>1 is faster); peak = allocation increase during the call; equal = every timed call bit-identical to main. PR inputs: K 535..1839, npx [25600], work 1275386..7933833.

| arm | routes | ms_median | ms_min | ms_mean_of_min | ret_ms | wall_ms | x_main | peak_mib | peak_mib_max | equal |
|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 32 | 2.70 | 2.69 | 2.95 | 1.12 | 2.70 | 1.00 | 311.60 | 583.67 | yes |
| pr | dense 32 | 2.89 | 2.87 | 3.14 | 1.32 | 2.89 | 0.94 | 311.64 | 583.72 | yes |
| rec | dense 30; dense/dense 2 | 2.71 | 2.69 | 2.98 | 1.13 | 2.71 | 1.00 | 311.60 | 583.67 | yes |

### Profiler split per call, AMP (16 calls, medians)

syncs = cudaStreamSynchronize per call (sync study on GB10: main 5, PR 14 AMP row-block / 6 FP32 dense, rec 5); sync_debug = synchronizing calls flagged by torch sync-debug mode; sync_wait = host time blocked in syncs; sync_ops = host time of ops that read device values (item, nonzero, unique, bincount, D2H copies); cpu_side = profiled host time minus sync_wait. Profiler overhead inflates host times.

| arm | routes | syncs | sync_debug | sync_wait_ms | sync_ops_ms | cpu_side_ms | gpu_kernel_ms | aten | launches | driver_launches | DtoH | HtoD_pageable | unclassified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 16 | 5.00 | 5.00 | 0.01 | 0.17 | 2.35 | 1.82 | 752.00 | 192.00 | 14.00 | 3.00 | 0.00 | - |
| pr | rowblock 16 | 14.00 | 14.00 | 0.48 | 0.68 | 2.98 | 1.29 | 987.00 | 236.00 | 9.00 | 11.00 | 1.00 | - |
| rec | rowblock_hoist2 15; rowblock_hoist2/rowblock_hoist2 1 | 5.00 | 5.00 | 0.01 | 0.17 | 2.25 | 1.23 | 575.00 | 185.00 | 9.00 | 3.00 | 0.00 | - |

<details><summary>Sync sites (first case)</summary>

```
main: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_main.py:463: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_main.py:469: n = torch.bincount(ub, minlength=self.bs); 1x tal_main.py:472: r, counts = order.argsort()[ub], n[order].tolist()
pr: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_pr.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_pr.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_pr.py:477: c = torch.minimum(c, pd_bboxes.new_tensor([mw, mh] * 2)); 1x tal_pr.py:482: counts = counts.tolist()  # one host transfer; 8x tal_pr.py:519: gj[:G], gj[G] = gt_masks[o[j]], 1
rec: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_rec.py:469: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_rec.py:478: n = torch.bincount(ub, minlength=self.bs); 1x tal_rec.py:521: counts = counts.tolist()  # one host transfer
```
</details>

### Profiler split per call, FP32 (16 calls, medians)

syncs = cudaStreamSynchronize per call (sync study on GB10: main 5, PR 14 AMP row-block / 6 FP32 dense, rec 5); sync_debug = synchronizing calls flagged by torch sync-debug mode; sync_wait = host time blocked in syncs; sync_ops = host time of ops that read device values (item, nonzero, unique, bincount, D2H copies); cpu_side = profiled host time minus sync_wait. Profiler overhead inflates host times.

| arm | routes | syncs | sync_debug | sync_wait_ms | sync_ops_ms | cpu_side_ms | gpu_kernel_ms | aten | launches | driver_launches | DtoH | HtoD_pageable | unclassified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 16 | 5.00 | 5.00 | 0.01 | 0.18 | 2.45 | 2.10 | 747.00 | 192.00 | 13.00 | 3.00 | 0.00 | - |
| pr | dense 16 | 6.00 | 6.00 | 0.01 | 0.18 | 2.76 | 2.13 | 831.00 | 215.00 | 13.00 | 3.00 | 1.00 | - |
| rec | dense 15; dense/dense 1 | 5.00 | 5.00 | 0.01 | 0.17 | 2.43 | 2.10 | 744.00 | 192.00 | 13.00 | 3.00 | 0.00 | - |

<details><summary>Sync sites (first case)</summary>

```
main: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_main.py:463: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_main.py:469: n = torch.bincount(ub, minlength=self.bs); 1x tal_main.py:472: r, counts = order.argsort()[ub], n[order].tolist()
pr: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_pr.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_pr.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_pr.py:477: c = torch.minimum(c, pd_bboxes.new_tensor([mw, mh] * 2)); 1x tal_pr.py:482: counts = counts.tolist()  # one host transfer
rec: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_rec.py:469: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_rec.py:478: n = torch.bincount(ub, minlength=self.bs); 1x tal_rec.py:521: counts = counts.tolist()  # one host transfer
```
</details>

### Training A/B (YOLO().train, the `yolo segment train` path)

s/it = median time between consecutive batch starts after the warm-up iterations (per run; s_it_median = median over repeats), 4 decimals; memory = torch peak allocated / reserved over training epochs (the nvidia-smi peak is not in this table, see below); call_ms = median CUDA-event time of one pair_overlaps call in timed training iterations; call_ms_per_it = summed pair_overlaps time per iteration; mAP = final validation of the run.

| arm | amp | repeats | s_it_median | s_it_runs | timed_it | torch_alloc_mib | torch_reserved_mib | call_ms | call_ms_per_it | mask_map | box_map | shared |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 1 | 3 | 0.0452 | 0.0452; 0.0452; 0.0444 | 65 | 2368.34 | 3454.00 | 2.75 | 5.93 | 0.43 | 0.50 | no |
| pr | 1 | 3 | 0.0455 | 0.0447; 0.0455; 0.0458 | 65 | 2260.52 | 3456.00 | 2.99 | 6.18 | 0.43 | 0.50 | no |
| rec | 1 | 3 | 0.0438 | 0.0432; 0.0438; 0.0440 | 65 | 2277.31 | 3456.00 | 2.15 | 4.55 | 0.43 | 0.50 | no |
| main | 0 | 3 | 0.0542 | 0.0541; 0.0542; 0.0543 | 65 | 3833.32 | 6768.00 | 3.10 | 6.62 | 0.43 | 0.50 | no |
| pr | 0 | 3 | 0.0549 | 0.0549; 0.0549; 0.0550 | 65 | 3827.62 | 6768.00 | 3.36 | 7.09 | 0.43 | 0.50 | no |
| rec | 0 | 3 | 0.0544 | 0.0542; 0.0545; 0.0544 | 65 | 3832.70 | 6768.00 | 3.10 | 6.63 | 0.43 | 0.50 | no |

### nvidia-smi process peak per run (NOT comparable across arms)

Polled every 0.5 s. The values are bimodal across repeats of the same arm (e.g. main AMP 0 r1 vs r2) and follow how many poller samples landed on a short peak, so a median or an arm-to-arm difference of this column says nothing about the arms. Use torch_alloc_mib / torch_reserved_mib above.

| arm | amp | smi_peak_mib_per_run |
|---|---|---|
| main | 1 | r1 2998; r2 3874; r3 3002 |
| pr | 1 | r1 3004; r2 3002; r3 3878 |
| rec | 1 | r1 3002; r2 3878; r3 3848 |
| main | 0 | r1 7184; r2 5078; r3 5078 |
| pr | 0 | r1 5078; r2 5078; r3 7184 |
| rec | 0 | r1 7184; r2 7214; r3 7186 |

### Training identity against main (run 1 of the same AMP setting)

Same-arm repeats (main_r2, main_r3) give the determinism floor: if they already differ, a cross-arm difference is ordinary nondeterminism; the per-call replay above is the authoritative bit-identity test. pr_routes label runs use the route-logging PR copy.

| run | vs | warmup_calls_bit_equal | results_csv_losses_equal | last_pt_equal |
|---|---|---|---|---|
| main_amp1_r2 | main_amp1_r1 | 20/20 | yes | yes |
| main_amp1_r3 | main_amp1_r1 | 20/20 | yes | yes |
| pr_amp1_r1 | main_amp1_r1 | 20/20 | yes | yes |
| pr_amp1_r2 | main_amp1_r1 | 20/20 | yes | yes |
| pr_amp1_r3 | main_amp1_r1 | 20/20 | yes | yes |
| prroutes_amp1_label | main_amp1_r1 | 20/20 | yes | yes |
| rec_amp1_r1 | main_amp1_r1 | 20/20 | yes | yes |
| rec_amp1_r2 | main_amp1_r1 | 20/20 | yes | yes |
| rec_amp1_r3 | main_amp1_r1 | 20/20 | yes | yes |
| main_amp0_r2 | main_amp0_r1 | 20/20 | yes | yes |
| main_amp0_r3 | main_amp0_r1 | 20/20 | yes | yes |
| pr_amp0_r1 | main_amp0_r1 | 20/20 | yes | yes |
| pr_amp0_r2 | main_amp0_r1 | 20/20 | yes | yes |
| pr_amp0_r3 | main_amp0_r1 | 20/20 | yes | yes |
| prroutes_amp0_label | main_amp0_r1 | 20/20 | yes | yes |
| rec_amp0_r1 | main_amp0_r1 | 20/20 | yes | yes |
| rec_amp0_r2 | main_amp0_r1 | 20/20 | yes | yes |
| rec_amp0_r3 | main_amp0_r1 | 20/20 | yes | yes |

### pair_overlaps routes in training (timed iterations; PR from the route-logging label run, rec from its own trace)

| run | route | calls | ms_median | ms_min |
|---|---|---|---|---|
| prroutes_amp0_label | crop | 3 | 3.78 | 3.41 |
| prroutes_amp0_label | dense | 137 | 3.30 | 2.16 |
| prroutes_amp1_label | crop | 3 | 3.39 | 3.03 |
| prroutes_amp1_label | mixed | 2 | 4.83 | 4.80 |
| prroutes_amp1_label | rowblock | 135 | 2.98 | 2.39 |
| rec_amp0_r1 | crop | 3 | 3.15 | 3.03 |
| rec_amp0_r1 | dense | 130 | 2.99 | 1.91 |
| rec_amp0_r1 | dense/dense | 7 | 5.66 | 5.17 |
| rec_amp0_r2 | crop | 3 | 3.25 | 2.83 |
| rec_amp0_r2 | dense | 130 | 3.05 | 1.92 |
| rec_amp0_r2 | dense/dense | 7 | 5.69 | 5.17 |
| rec_amp0_r3 | crop | 3 | 3.24 | 2.82 |
| rec_amp0_r3 | dense | 130 | 3.02 | 1.91 |
| rec_amp0_r3 | dense/dense | 7 | 5.75 | 5.15 |
| rec_amp1_r1 | crop | 3 | 2.86 | 2.41 |
| rec_amp1_r1 | rowblock_hoist2 | 131 | 2.09 | 1.67 |
| rec_amp1_r1 | rowblock_hoist2/dense | 2 | 3.50 | 3.44 |
| rec_amp1_r1 | rowblock_hoist2/rowblock_hoist2 | 4 | 3.48 | 3.18 |
| rec_amp1_r2 | crop | 3 | 2.87 | 2.48 |
| rec_amp1_r2 | rowblock_hoist2 | 131 | 2.11 | 1.73 |
| rec_amp1_r2 | rowblock_hoist2/dense | 2 | 3.53 | 3.42 |
| rec_amp1_r2 | rowblock_hoist2/rowblock_hoist2 | 4 | 3.52 | 3.19 |
| rec_amp1_r3 | crop | 3 | 2.86 | 2.51 |
| rec_amp1_r3 | rowblock_hoist2 | 131 | 2.10 | 1.67 |
| rec_amp1_r3 | rowblock_hoist2/dense | 2 | 3.55 | 3.45 |
| rec_amp1_r3 | rowblock_hoist2/rowblock_hoist2 | 4 | 3.56 | 3.14 |

