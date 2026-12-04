## Benchmark of PR #27495 on NVIDIA GeForce RTX 5080 (20261203-163809)

- dataset `coco128-seg.yaml`, imgsz 640, batch 8, weights `yolo26n-seg.pt`
- NVIDIA GeForce RTX 5080 (15.6 GiB), driver 615.71.09, torch 2.7.1+cu128 (CUDA 12.8), Python 3.11.18, Ubuntu 26.04.1 LTS
- main `d0a5f04158`, PR head `e50a0adc9d`, rec = sync-study prototype (PR file at a49c25ce7 + flags early, lazy_mem, rb_noitem, hoist2_rb, xfer2, no_unique)
- PR v3 `5651bdbf20` (arms/tal_v3.py; route labels from arms/tal_v3_routes.py)
- tal.py sha256: tal_main `24b72bb41ff0`, tal_pr `fb004eddf47f`, tal_pr_routes `384874519c53`, tal_rec `8fb7adb08e79`, tal_v3 `5a6aee686838`, tal_v3_routes `5e129f1e21b3`, tal_var `65ef01aa8996`
- GPU idle checks: 21, not idle: 0

Route-logging copy: strip test passed; outputs bit-identical to the plain PR file on 80 cases: True; PR == main on all: True; rec == main on all: True; routes over the check cases: {'rowblock': 35, 'mixed': 1, 'dense': 38, 'crop': 6}

PR v3: route-logging copy bit-identical to plain v3 on all cases: True; v3 == main on all: True; v3 routes: {'rowblock': 23, 'crop': 32, 'dense': 25}; cases where v3's route differs from the PR's: ['cap_amp1:cap002', 'cap_amp1:cap004', 'cap_amp1:cap005', 'cap_amp1:cap014', 'cap_amp1:cap016', 'cap_amp1:cap020', 'cap_amp1:cap022', 'cap_amp1:cap023', 'cap_amp1:cap024', 'cap_amp1:cap026', 'cap_amp1:cap027', 'cap_amp1:cap030', 'cap_amp1:cap031', 'cap_amp0:cap002', 'cap_amp0:cap004', 'cap_amp0:cap005', 'cap_amp0:cap014', 'cap_amp0:cap016', 'cap_amp0:cap020', 'cap_amp0:cap022', 'cap_amp0:cap023', 'cap_amp0:cap024', 'cap_amp0:cap026', 'cap_amp0:cap027', 'cap_amp0:cap030', 'cap_amp0:cap031']

### Per-call replay, AMP (32 captured training calls, 30 interleaved rounds)

ms = CUDA-event span of one call (median over calls of the per-call median / minimum); ret = host time until the call returns; wall = until the device is drained; x_main = main ms / arm ms (>1 is faster); x_orig = orig (pre-#27435) ms / arm ms; peak = allocation increase during the call; equal = every timed call bit-identical to main. PR inputs: K 534..1839, npx [25600], work 0..7918790.

| arm | routes | ms_median | ms_min | ms_mean_of_min | ret_ms | wall_ms | x_main | peak_mib | peak_mib_max | equal |
|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 32 | 2.38 | 2.37 | 2.57 | 1.13 | 2.39 | 1.00 | 202.96 | 376.02 | yes |
| v3 | rowblock 19; crop 13 | 1.70 | 1.69 | 1.68 | 1.14 | 1.71 | 1.40 | 156.77 | 319.79 | yes |

### Per-call replay, FP32 (32 captured training calls, 30 interleaved rounds)

ms = CUDA-event span of one call (median over calls of the per-call median / minimum); ret = host time until the call returns; wall = until the device is drained; x_main = main ms / arm ms (>1 is faster); x_orig = orig (pre-#27435) ms / arm ms; peak = allocation increase during the call; equal = every timed call bit-identical to main. PR inputs: K 535..1839, npx [25600], work 0..7933833.

| arm | routes | ms_median | ms_min | ms_mean_of_min | ret_ms | wall_ms | x_main | peak_mib | peak_mib_max | equal |
|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 32 | 2.70 | 2.68 | 2.95 | 1.13 | 2.70 | 1.00 | 311.60 | 583.67 | yes |
| v3 | dense 19; crop 13 | 2.22 | 2.21 | 2.28 | 1.15 | 2.23 | 1.21 | 311.62 | 549.11 | yes |

### Profiler split per call, AMP (16 calls, medians)

syncs = cudaStreamSynchronize per call (sync study on GB10: main 5, PR 14 AMP row-block / 6 FP32 dense, rec 5); sync_debug = synchronizing calls flagged by torch sync-debug mode; sync_wait = host time blocked in syncs; sync_ops = host time of ops that read device values (item, nonzero, unique, bincount, D2H copies); cpu_side = profiled host time minus sync_wait. Profiler overhead inflates host times.

| arm | routes | syncs | sync_debug | sync_wait_ms | sync_ops_ms | cpu_side_ms | gpu_kernel_ms | aten | launches | driver_launches | DtoH | HtoD_pageable | unclassified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 16 | 5.00 | 5.00 | 0.01 | 0.17 | 2.38 | 1.82 | 752.00 | 192.00 | 14.00 | 3.00 |  | - |
| v3 | rowblock 12; crop 4 | 5.00 | 5.00 | 0.01 | 0.18 | 2.35 | 1.17 | 581.00 | 185.00 | 9.00 | 3.00 |  | - |

<details><summary>Sync sites (first case)</summary>

```
main: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_main.py:463: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_main.py:469: n = torch.bincount(ub, minlength=self.bs); 1x tal_main.py:472: r, counts = order.argsort()[ub], n[order].tolist()
v3: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_v3.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_v3.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_v3.py:490: host = host.tolist()  # one host transfer
```
</details>

### Profiler split per call, FP32 (16 calls, medians)

syncs = cudaStreamSynchronize per call (sync study on GB10: main 5, PR 14 AMP row-block / 6 FP32 dense, rec 5); sync_debug = synchronizing calls flagged by torch sync-debug mode; sync_wait = host time blocked in syncs; sync_ops = host time of ops that read device values (item, nonzero, unique, bincount, D2H copies); cpu_side = profiled host time minus sync_wait. Profiler overhead inflates host times.

| arm | routes | syncs | sync_debug | sync_wait_ms | sync_ops_ms | cpu_side_ms | gpu_kernel_ms | aten | launches | driver_launches | DtoH | HtoD_pageable | unclassified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 16 | 5.00 | 5.00 | 0.01 | 0.18 | 2.54 | 2.10 | 747.00 | 192.00 | 13.00 | 3.00 |  | - |
| v3 | dense 12; crop 4 | 5.00 | 5.00 | 0.01 | 0.18 | 2.58 | 1.83 | 744.00 | 192.00 | 13.00 | 3.00 |  | - |

<details><summary>Sync sites (first case)</summary>

```
main: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_main.py:463: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_main.py:469: n = torch.bincount(ub, minlength=self.bs); 1x tal_main.py:472: r, counts = order.argsort()[ub], n[order].tolist()
v3: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_v3.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_v3.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_v3.py:490: host = host.tolist()  # one host transfer
```
</details>

### Synthetic per-call, AMP (9 workloads, 30 interleaved rounds)

case = kind,imgsz,batch (synth.gen, seed 0); ms = CUDA-event median / min of one call; <arm>_x = main median / arm median (>1 is faster); <arm>_xo = orig (pre-#27435) median / arm median; peak = allocation increase during the call (MiB); routes from the route-logging copies (pr, v3) and rec's TRACE; equal = every call of every arm bit-identical to main; K = anchor-gt pairs routed (PR record).

| case | K | rounds | routes | main_ms | v3_ms | v3_x | main_peak | v3_peak | equal | oom |
|---|---|---|---|---|---|---|---|---|---|---|
| small,640,8 |  | 30 | v3 crop | 6.092 / 6.045 | 2.071 / 2.032 | 2.94 | 604.38 | 267.78 | yes | - |
| mixed,640,8 |  | 30 | v3 crop | 9.011 / 8.988 | 3.698 / 3.662 | 2.44 | 714.38 | 326.38 | yes | - |
| tiny,640,8 |  | 30 | v3 crop | 56.845 / 56.789 | 7.077 / 7.038 | 8.03 | 1429.41 | 521.33 | yes | - |
| few,640,8 |  | 30 | v3 rowblock | 1.096 / 1.080 | 1.041 / 1.030 | 1.05 | 75.47 | 75.47 | yes | - |
| medium,640,8 |  | 30 | v3 rowblock | 1.510 / 1.492 | 1.347 / 1.339 | 1.12 | 110.77 | 110.82 | yes | - |
| large,640,8 |  | 30 | v3 rowblock | 7.836 / 7.809 | 5.615 / 5.584 | 1.40 | 779.15 | 552.57 | yes | - |
| huge,640,8 |  | 30 | v3 dense | 1.085 / 1.074 | 1.097 / 1.088 | 0.99 | 50.62 | 50.63 | yes | - |
| small,640,16 |  | 30 | v3 crop | 10.403 / 10.373 | 2.847 / 2.812 | 3.65 | 730.86 | 283.70 | yes | - |
| large,640,16 |  | 30 | v3 rowblock | 13.656 / 13.610 | 9.354 / 9.335 | 1.46 | 796.65 | 581.83 | yes | - |

### Synthetic per-call, FP32 (9 workloads, 30 interleaved rounds)

case = kind,imgsz,batch (synth.gen, seed 0); ms = CUDA-event median / min of one call; <arm>_x = main median / arm median (>1 is faster); <arm>_xo = orig (pre-#27435) median / arm median; peak = allocation increase during the call (MiB); routes from the route-logging copies (pr, v3) and rec's TRACE; equal = every call of every arm bit-identical to main; K = anchor-gt pairs routed (PR record).

| case | K | rounds | routes | main_ms | v3_ms | v3_x | main_peak | v3_peak | equal | oom |
|---|---|---|---|---|---|---|---|---|---|---|
| small,640,8 |  | 30 | v3 crop | 7.143 / 7.129 | 2.655 / 2.639 | 2.69 | 756.59 | 495.48 | yes | - |
| mixed,640,8 |  | 30 | v3 crop | 10.730 / 10.709 | 4.624 / 4.602 | 2.32 | 944.23 | 556.31 | yes | - |
| tiny,640,8 |  | 30 | v3 crop | 64.373 / 64.335 | 10.793 / 10.770 | 5.96 | 1832.92 | 923.00 | yes | - |
| few,640,8 |  | 30 | v3 dense | 1.206 / 1.195 | 1.216 / 1.200 | 0.99 | 97.23 | 97.24 | yes | - |
| medium,640,8 |  | 30 | v3 dense | 1.716 / 1.696 | 1.811 / 1.790 | 0.95 | 178.49 | 178.55 | yes | - |
| large,640,8 |  | 30 | v3 dense | 9.309 / 9.274 | 9.431 / 9.372 | 0.99 | 1030.79 | 1031.27 | yes | - |
| huge,640,8 |  | 30 | v3 dense | 1.083 / 1.074 | 1.096 / 1.084 | 0.99 | 50.31 | 50.32 | yes | - |
| small,640,16 |  | 30 | v3 crop | 12.337 / 12.281 | 3.980 / 3.918 | 3.10 | 956.48 | 508.61 | yes | - |
| large,640,16 |  | 30 | v3 dense | 16.222 / 16.204 | 16.313 / 16.298 | 0.99 | 1051.76 | 1052.63 | yes | - |

### Training A/B (YOLO().train, the `yolo segment train` path)

s/it = median time between consecutive batch starts after the warm-up iterations (per run; s_it_median = median over repeats), 4 decimals; x_main / x_orig = main / orig (pre-#27435) s_it_median over the arm's (>1 is faster); memory = torch peak allocated / reserved over training epochs (the nvidia-smi peak is not in this table, see below); call_ms = median CUDA-event time of one pair_overlaps call in timed training iterations; call_ms_per_it = summed pair_overlaps time per iteration; mAP = final validation of the run.

| arm | amp | repeats | s_it_median | s_it_runs | x_main | timed_it | torch_alloc_mib | torch_reserved_mib | call_ms | call_ms_per_it | mask_map | box_map | shared |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 1 | 3 | 0.0452 | 0.0456; 0.0452; 0.0450 | 1.00 | 65 | 2368.34 | 3454.00 | 2.75 | 5.95 | 0.43 | 0.50 | no |
| v3 | 1 | 3 | 0.0432 | 0.0436; 0.0432; 0.0431 | 1.05 | 65 | 2292.70 | 3456.00 | 2.21 | 4.41 | 0.43 | 0.50 | no |
| main | 0 | 3 | 0.0546 | 0.0546; 0.0543; 0.0547 | 1.00 | 65 | 3862.44 | 6796.00 | 3.10 | 6.68 | 0.43 | 0.50 | no |
| v3 | 0 | 3 | 0.0532 | 0.0529; 0.0532; 0.0533 | 1.02 | 65 | 3769.72 | 6794.00 | 2.66 | 5.31 | 0.43 | 0.50 | no |

### nvidia-smi process peak per run (NOT comparable across arms)

Polled every 0.5 s. The values are bimodal across repeats of the same arm (e.g. main AMP 0 r1 vs r2) and follow how many poller samples landed on a short peak, so a median or an arm-to-arm difference of this column says nothing about the arms. Use torch_alloc_mib / torch_reserved_mib above.

| arm | amp | smi_peak_mib_per_run |
|---|---|---|
| main | 1 | r1 3872; r2 2998; r3 3872 |
| v3 | 1 | r1 3876; r2 3878; r3 3876 |
| main | 0 | r1 7212; r2 7210; r3 7212 |
| v3 | 0 | r1 5078; r2 7210; r3 7212 |

### Training identity against main (run 1 of the same AMP setting)

Same-arm repeats (main_r2, main_r3) give the determinism floor: if they already differ, a cross-arm difference is ordinary nondeterminism; the per-call replay above is the authoritative bit-identity test. pr_routes label runs use the route-logging PR copy.

| run | vs | warmup_calls_bit_equal | results_csv_losses_equal | last_pt_equal |
|---|---|---|---|---|
| main_amp1_r2 | main_amp1_r1 | 20/20 | yes | yes |
| main_amp1_r3 | main_amp1_r1 | 20/20 | yes | yes |
| v3_amp1_r1 | main_amp1_r1 | 20/20 | yes | yes |
| v3_amp1_r2 | main_amp1_r1 | 20/20 | yes | yes |
| v3_amp1_r3 | main_amp1_r1 | 20/20 | yes | yes |
| main_amp0_r2 | main_amp0_r1 | 20/20 | yes | yes |
| main_amp0_r3 | main_amp0_r1 | 20/20 | yes | yes |
| v3_amp0_r1 | main_amp0_r1 | 20/20 | yes | yes |
| v3_amp0_r2 | main_amp0_r1 | 20/20 | yes | yes |
| v3_amp0_r3 | main_amp0_r1 | 20/20 | yes | yes |

