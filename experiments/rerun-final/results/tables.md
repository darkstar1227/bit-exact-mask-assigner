## Task A: 100-iteration training (yolo26n-seg, 640 px, AMP)

reserved GiB at it0 → it30 → last; s/it = mean over the 100 iterations (including batch generation); peak = max allocated GiB over the 100 iterations; loss = 100-step trajectory identical to original rep 1.

| Batch | Rep | Arm | reserved GiB it0 → it30 → last | peak alloc GiB | s/it | step median s | loss = original |
|---|---|---|---|---|---|---|---|
| 8 | 1 | original | 3.67 → 6.66 → 7.66 | 3.57 | 0.234 | 0.189 | yes |
| 8 | 1 | #27435 | 2.65 → 3.21 → 3.21 | 2.74 | 0.206 | 0.163 | yes |
| 8 | 1 | final | 2.58 → 3.57 → 3.57 | 2.57 | 0.180 | 0.138 | yes |
| 8 | 2 | original | 3.67 → 6.66 → 7.66 | 3.57 | 0.233 | 0.190 | yes |
| 8 | 2 | #27435 | 2.65 → 3.21 → 3.21 | 2.74 | 0.205 | 0.163 | yes |
| 8 | 2 | final | 2.58 → 3.57 → 3.57 | 2.57 | 0.181 | 0.139 | yes |
| 8 | 3 | original | 3.67 → 6.66 → 7.66 | 3.57 | 0.235 | 0.191 | yes |
| 8 | 3 | #27435 | 2.65 → 3.21 → 3.21 | 2.74 | 0.206 | 0.163 | yes |
| 8 | 3 | final | 2.58 → 3.57 → 3.57 | 2.57 | 0.184 | 0.141 | yes |
| 16 | 1 | original | 5.85 → 10.80 → 10.80 | 5.50 | 0.416 | 0.352 | yes |
| 16 | 1 | #27435 | 4.80 → 5.80 → 5.80 | 4.82 | 0.364 | 0.305 | yes |
| 16 | 1 | final | 4.60 → 5.60 → 5.60 | 4.60 | 0.328 | 0.266 | yes |
| 16 | 2 | original | 5.85 → 10.80 → 10.80 | 5.50 | 0.415 | 0.351 | yes |
| 16 | 2 | #27435 | 4.80 → 5.80 → 5.80 | 4.82 | 0.366 | 0.305 | yes |
| 16 | 2 | final | 4.60 → 5.60 → 5.60 | 4.60 | 0.328 | 0.266 | yes |
| 16 | 3 | original | 5.85 → 10.80 → 10.80 | 5.50 | 0.417 | 0.353 | yes |
| 16 | 3 | #27435 | 4.80 → 5.80 → 5.80 | 4.82 | 0.367 | 0.304 | yes |
| 16 | 3 | final | 4.60 → 5.60 → 5.60 | 4.60 | 0.325 | 0.264 | yes |
| 32 | 1 | original | 9.72 → 11.63 → 11.63 | 9.35 | 0.787 | 0.688 | yes |
| 32 | 1 | #27435 | 9.08 → 9.55 → 9.56 | 8.76 | 0.700 | 0.601 | yes |
| 32 | 1 | final | 8.86 → 8.87 → 9.34 | 8.55 | 0.623 | 0.523 | yes |
| 32 | 2 | original | 9.72 → 11.63 → 11.63 | 9.35 | 0.790 | 0.692 | yes |
| 32 | 2 | #27435 | 9.08 → 9.55 → 9.56 | 8.76 | 0.699 | 0.602 | yes |
| 32 | 2 | final | 8.86 → 8.87 → 9.34 | 8.55 | 0.618 | 0.521 | yes |
| 32 | 3 | original | 9.72 → 11.63 → 11.63 | 9.35 | 0.788 | 0.691 | yes |
| 32 | 3 | #27435 | 9.08 → 9.55 → 9.56 | 8.76 | 0.710 | 0.612 | yes |
| 32 | 3 | final | 8.86 → 8.87 → 9.34 | 8.55 | 0.622 | 0.523 | yes |

Minimum s/it over reps (and ratio to original):

| Batch | original | #27435 | final | final / #27435 |
|---|---|---|---|---|
| 8 | 0.233 | 0.205 (0.88×) | 0.180 (0.77×) | 0.877 |
| 16 | 0.415 | 0.364 (0.88×) | 0.325 (0.78×) | 0.893 |
| 32 | 0.787 | 0.699 (0.89×) | 0.618 (0.79×) | 0.885 |

Loss trajectories identical to original rep 1 (total loss and the loss items, every step): 27 of 27 runs.

## Task B: pair_overlaps per call on small problems

Mean over 6 captured training calls (3 iterations × topk 10 and 7) of the per-call minimum over 30 interleaved rounds; peak = mean per-call max_memory_allocated increase. All timed outputs torch.equal (and bit-equal) to original.

| imgsz | grid | batch | AMP | route (final) | pairs/call | original ms / MiB | #27435 ms / MiB | final ms / MiB | final / #27435 time (mean ms) | final / #27435 per call median (min–max) | final / original time | final / #27435 peak | equal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 224 | 56x56 | 8 | on | dense-rowblock | 21247 | 2.98 / 155 | 1.97 / 50 | 2.30 / 39 | 1.16 | 1.17 (1.11–1.25) | 0.77 | 0.78 | yes |
| 224 | 56x56 | 8 | off | dense-plain | 21247 | 3.23 / 154 | 2.24 / 71 | 2.40 / 71 | 1.07 | 1.07 (1.06–1.09) | 0.74 | 1.00 | yes |
| 640 | 160x160 | 1 | on | dense-rowblock;window | 2611 | 3.53 / 189 | 2.26 / 54 | 1.72 / 45 | 0.76 | 0.84 (0.58–0.99) | 0.49 | 0.82 | yes |
| 640 | 160x160 | 1 | off | dense-plain;window | 2611 | 3.94 / 190 | 2.65 / 86 | 2.44 / 83 | 0.92 | 1.08 (0.58–1.13) | 0.62 | 0.96 | yes |
| 320 | 80x80 | 8 | on | dense-rowblock | 21234 | 7.56 / 444 | 4.77 / 134 | 4.12 / 101 | 0.86 | 0.86 (0.84–0.89) | 0.54 | 0.76 | yes |
| 320 | 80x80 | 8 | off | dense-plain | 21234 | 8.30 / 440 | 5.53 / 201 | 5.69 / 201 | 1.03 | 1.03 (1.02–1.04) | 0.69 | 1.00 | yes |

## Task C: element counts of yolo26n-seg.yaml

| nc | parameters (model summary) | state_dict elements (parameters + BN buffers) | BN layers |
|---|---|---|---|
| 1 | 3,053,055 | 3,073,909 | 134 |
| 2 | 3,053,510 | 3,074,364 | 134 |
| 80 | 3,126,280 | 3,147,710 | 134 |
