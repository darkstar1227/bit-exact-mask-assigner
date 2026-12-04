## Benchmark of PR #27495 on NVIDIA GeForce RTX 5080 (20261203-164550)

- dataset `sn7_tiles512.yaml`, imgsz 512, batch 4, weights `yolo26n-seg.pt`
- NVIDIA GeForce RTX 5080 (15.6 GiB), driver 615.71.09, torch 2.7.1+cu128 (CUDA 12.8), Python 3.11.18, Ubuntu 26.04.1 LTS
- main `d0a5f04158`, PR head `e50a0adc9d`, rec = sync-study prototype (PR file at a49c25ce7 + flags early, lazy_mem, rb_noitem, hoist2_rb, xfer2, no_unique)
- PR v3 `5651bdbf20` (arms/tal_v3.py; route labels from arms/tal_v3_routes.py)
- tal.py sha256: tal_main `24b72bb41ff0`, tal_pr `fb004eddf47f`, tal_pr_routes `384874519c53`, tal_rec `8fb7adb08e79`, tal_v3 `5a6aee686838`, tal_v3_routes `5e129f1e21b3`, tal_var `65ef01aa8996`
- GPU idle checks: 19, not idle: 0

Route-logging copy: strip test passed; outputs bit-identical to the plain PR file on 80 cases: True; PR == main on all: True; rec == main on all: True; routes over the check cases: {'crop': 48, 'rowblock': 15, 'dense': 17}

PR v3: route-logging copy bit-identical to plain v3 on all cases: True; v3 == main on all: True; v3 routes: {'crop': 66, 'dense': 10, 'rowblock': 4}; cases where v3's route differs from the PR's: ['cap_amp1:cap002', 'cap_amp1:cap003', 'cap_amp1:cap006', 'cap_amp1:cap007', 'cap_amp1:cap010', 'cap_amp1:cap018', 'cap_amp1:cap019', 'cap_amp1:cap020', 'cap_amp1:cap021', 'cap_amp1:cap024', 'cap_amp1:cap025', 'cap_amp0:cap006', 'cap_amp0:cap007', 'cap_amp0:cap010', 'cap_amp0:cap018', 'cap_amp0:cap019', 'cap_amp0:cap020', 'cap_amp0:cap021', 'cap_amp0:cap024', 'cap_amp0:cap025']

### Per-call replay, AMP (32 captured training calls, 30 interleaved rounds)

ms = CUDA-event span of one call (median over calls of the per-call median / minimum); ret = host time until the call returns; wall = until the device is drained; x_main = main ms / arm ms (>1 is faster); x_orig = orig (pre-#27435) ms / arm ms; peak = allocation increase during the call; equal = every timed call bit-identical to main. PR inputs: K 1374..6734, npx [16384], work 0..18399990.

| arm | routes | ms_median | ms_min | ms_mean_of_min | ret_ms | wall_ms | x_main | peak_mib | peak_mib_max | equal |
|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 32 | 7.59 | 7.58 | 11.74 | 1.66 | 7.60 | 1.00 | 585.57 | 1683.94 | yes |
| v3 | crop 30; dense 2 | 3.12 | 3.10 | 3.97 | 2.04 | 3.13 | 2.43 | 332.72 | 895.12 | yes |

### Per-call replay, FP32 (32 captured training calls, 30 interleaved rounds)

ms = CUDA-event span of one call (median over calls of the per-call median / minimum); ret = host time until the call returns; wall = until the device is drained; x_main = main ms / arm ms (>1 is faster); x_orig = orig (pre-#27435) ms / arm ms; peak = allocation increase during the call; equal = every timed call bit-identical to main. PR inputs: K 1374..6734, npx [16384], work 0..18379436.

| arm | routes | ms_median | ms_min | ms_mean_of_min | ret_ms | wall_ms | x_main | peak_mib | peak_mib_max | equal |
|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 32 | 8.26 | 8.24 | 12.28 | 1.73 | 8.26 | 1.00 | 639.88 | 1685.05 | yes |
| v3 | crop 30; dense 2 | 3.37 | 3.36 | 4.29 | 2.12 | 3.38 | 2.45 | 515.59 | 896.46 | yes |

### Profiler split per call, AMP (16 calls, medians)

syncs = cudaStreamSynchronize per call (sync study on GB10: main 5, PR 14 AMP row-block / 6 FP32 dense, rec 5); sync_debug = synchronizing calls flagged by torch sync-debug mode; sync_wait = host time blocked in syncs; sync_ops = host time of ops that read device values (item, nonzero, unique, bincount, D2H copies); cpu_side = profiled host time minus sync_wait. Profiler overhead inflates host times.

| arm | routes | syncs | sync_debug | sync_wait_ms | sync_ops_ms | cpu_side_ms | gpu_kernel_ms | aten | launches | driver_launches | DtoH | HtoD_pageable | unclassified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | dense 16 | 5.00 | 5.00 | 0.17 | 0.36 | 2.89 | 6.25 | 789.00 | 210.00 | 13.50 | 3.00 |  | - |
| v3 | crop 14; dense 2 | 5.00 | 5.00 | 0.17 | 0.37 | 3.23 | 2.19 | 811.00 | 311.00 | 2.00 | 3.00 |  | - |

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
| main | dense 16 | 5.00 | 5.00 | 0.16 | 0.37 | 2.83 | 6.45 | 784.00 | 210.00 | 12.00 | 3.00 |  | - |
| v3 | crop 14; dense 2 | 5.00 | 5.00 | 0.16 | 0.37 | 3.27 | 2.45 | 806.00 | 312.00 | 0.00 | 3.00 |  | - |

<details><summary>Sync sites (first case)</summary>

```
main: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_main.py:463: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_main.py:469: n = torch.bincount(ub, minlength=self.bs); 1x tal_main.py:472: r, counts = order.argsort()[ub], n[order].tolist()
v3: 1x functional.py:995: output, inverse_indices, counts = torch._unique2(; 1x tal_v3.py:464: sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1; 2x tal_v3.py:470: n = torch.bincount(ub, minlength=self.bs); 1x tal_v3.py:490: host = host.tolist()  # one host transfer
```
</details>

### Training A/B (YOLO().train, the `yolo segment train` path)

s/it = median time between consecutive batch starts after the warm-up iterations (per run; s_it_median = median over repeats), 4 decimals; x_main / x_orig = main / orig (pre-#27435) s_it_median over the arm's (>1 is faster); memory = torch peak allocated / reserved over training epochs (the nvidia-smi peak is not in this table, see below); call_ms = median CUDA-event time of one pair_overlaps call in timed training iterations; call_ms_per_it = summed pair_overlaps time per iteration; mAP = final validation of the run.

| arm | amp | repeats | s_it_median | s_it_runs | x_main | timed_it | torch_alloc_mib | torch_reserved_mib | call_ms | call_ms_per_it | mask_map | box_map | shared |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 1 | 3 | 0.1887 | 0.1859; 0.1940; 0.1887 | 1.00 | 463 | 13850.99 | 15406.00 | 15.21 | 35.19 | 0.01 | 0.01 | no |
| v3 | 1 | 3 | 0.1715 | 0.1713; 0.1715; 0.1758 | 1.10 | 463 | 11947.80 | 14380.00 | 8.14 | 19.92 | 0.01 | 0.01 | no |
| main | 0 | 3 | 0.1934 | 0.1951; 0.1934; 0.1871 | 1.00 | 463 | 13936.63 | 15466.00 | 15.94 | 36.19 | 0.01 | 0.01 | no |
| v3 | 0 | 3 | 0.1750 | 0.1742; 0.1750; 0.1761 | 1.11 | 463 | 11983.08 | 14500.00 | 8.33 | 20.07 | 0.01 | 0.01 | no |

### nvidia-smi process peak per run (NOT comparable across arms)

Polled every 0.5 s. The values are bimodal across repeats of the same arm (e.g. main AMP 0 r1 vs r2) and follow how many poller samples landed on a short peak, so a median or an arm-to-arm difference of this column says nothing about the arms. Use torch_alloc_mib / torch_reserved_mib above.

| arm | amp | smi_peak_mib_per_run |
|---|---|---|
| main | 1 | r1 15652; r2 15824; r3 9200 |
| v3 | 1 | r1 7860; r2 14798; r3 7860 |
| main | 0 | r1 15882; r2 700; r3 15880 |
| v3 | 0 | r1 7658; r2 7658; r3 7658 |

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

