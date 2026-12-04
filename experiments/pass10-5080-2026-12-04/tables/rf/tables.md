## Task A: 100-iteration training (yolo26n-seg, 640 px, AMP)

reserved GiB at it0 → it30 → last; s/it = mean over the 100 iterations (including batch generation); peak = max allocated GiB over the 100 iterations; loss = 100-step trajectory identical to original rep 1.

| Batch | Rep | Arm | reserved GiB it0 → it30 → last | peak alloc GiB | s/it | step median s | loss = original |
|---|---|---|---|---|---|---|---|
| 8 | 1 | original | 3.65 → 5.65 → 6.65 | 3.47 | 0.219 | 0.062 | yes |
| 8 | 1 | #27435 | 2.63 → 3.13 → 3.13 | 2.72 | 0.242 | 0.055 | yes |
| 8 | 1 | final | 2.37 → 2.63 → 2.63 | 2.38 | 0.227 | 0.048 | yes |
| 8 | 2 | original | 3.65 → 5.65 → 6.65 | 3.47 | 0.248 | 0.062 | yes |
| 8 | 2 | #27435 | 2.63 → 3.13 → 3.13 | 2.72 | 0.209 | 0.055 | yes |
| 8 | 2 | final | 2.37 → 2.63 → 2.63 | 2.38 | 0.238 | 0.048 | yes |
| 8 | 3 | original | 3.65 → 5.65 → 6.65 | 3.47 | 0.215 | 0.062 | yes |
| 8 | 3 | #27435 | 2.63 → 3.13 → 3.13 | 2.72 | 0.238 | 0.056 | yes |
| 8 | 3 | final | 2.37 → 2.63 → 2.63 | 2.38 | 0.217 | 0.048 | yes |
| 16 | 1 | original | 5.81 → 11.72 → 11.72 | 5.40 | 0.295 | 0.102 | yes |
| 16 | 1 | #27435 | 4.83 → 5.83 → 5.83 | 4.77 | 0.271 | 0.090 | yes |
| 16 | 1 | final | 4.68 → 5.68 → 5.68 | 4.34 | 0.290 | 0.077 | yes |
| 16 | 2 | original | 5.81 → 11.72 → 11.72 | 5.40 | 0.316 | 0.103 | yes |
| 16 | 2 | #27435 | 4.83 → 5.83 → 5.83 | 4.77 | 0.303 | 0.090 | yes |
| 16 | 2 | final | 4.68 → 5.68 → 5.68 | 4.34 | 0.262 | 0.076 | yes |
| 16 | 3 | original | 5.81 → 11.72 → 11.72 | 5.40 | 0.285 | 0.102 | yes |
| 16 | 3 | #27435 | 4.83 → 5.83 → 5.83 | 4.77 | 0.306 | 0.090 | yes |
| 16 | 3 | final | 4.68 → 5.68 → 5.68 | 4.34 | 0.288 | 0.076 | yes |
| 32 | 1 | original | 9.71 → 10.72 → 10.72 | 9.31 | 0.442 | 0.197 | yes |
| 32 | 1 | #27435 | 9.35 → 9.37 → 9.62 | 8.72 | 0.434 | 0.172 | yes |
| 32 | 1 | final | 8.93 → 8.94 → 8.94 | 8.28 | 0.379 | 0.147 | yes |
| 32 | 2 | original | 9.71 → 10.72 → 10.72 | 9.31 | 0.437 | 0.197 | yes |
| 32 | 2 | #27435 | 9.35 → 9.37 → 9.62 | 8.72 | 0.435 | 0.174 | yes |
| 32 | 2 | final | 8.93 → 8.94 → 8.94 | 8.28 | 0.387 | 0.147 | yes |
| 32 | 3 | original | 9.71 → 10.72 → 10.72 | 9.31 | 0.454 | 0.198 | yes |
| 32 | 3 | #27435 | 9.35 → 9.37 → 9.62 | 8.72 | 0.402 | 0.172 | yes |
| 32 | 3 | final | 8.93 → 8.94 → 8.94 | 8.28 | 0.412 | 0.148 | yes |

Minimum s/it over reps (and ratio to original):

| Batch | original | #27435 | final | final / #27435 |
|---|---|---|---|---|
| 8 | 0.215 | 0.209 (0.97×) | 0.217 (1.01×) | 1.037 |
| 16 | 0.285 | 0.271 (0.95×) | 0.262 (0.92×) | 0.966 |
| 32 | 0.437 | 0.402 (0.92×) | 0.379 (0.87×) | 0.943 |

Loss trajectories identical to original rep 1 (total loss and the loss items, every step): 27 of 27 runs.

## Task B: pair_overlaps per call on small problems

Mean over 6 captured training calls (3 iterations × topk 10 and 7) of the per-call minimum over 30 interleaved rounds; peak = mean per-call max_memory_allocated increase. All timed outputs torch.equal (and bit-equal) to original.

| imgsz | grid | batch | AMP | route (final) | pairs/call | original ms / MiB | #27435 ms / MiB | final ms / MiB | final / #27435 time (mean ms) | final / #27435 per call median (min–max) | final / original time | final / #27435 peak | equal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 224 | 56x56 | 8 | on | dense-rowblock | 21247 | 1.21 / 152 | 1.00 / 50 | 1.17 / 38 | 1.18 | 1.18 (1.14–1.21) | 0.96 | 0.77 | yes |
| 224 | 56x56 | 8 | off | dense-plain | 21247 | 1.28 / 157 | 1.05 / 72 | 1.06 / 72 | 1.01 | 1.01 (1.01–1.01) | 0.83 | 1.00 | yes |
| 640 | 160x160 | 1 | on | dense-rowblock;window | 2611 | 1.45 / 191 | 1.18 / 55 | 1.10 / 42 | 0.93 | 0.89 (0.82–1.15) | 0.76 | 0.76 | yes |
| 640 | 160x160 | 1 | off | dense-plain;window | 2611 | 1.50 / 191 | 1.23 / 87 | 1.20 / 80 | 0.98 | 1.01 (0.84–1.05) | 0.80 | 0.92 | yes |
| 320 | 80x80 | 8 | on | dense-rowblock;window | 21234 | 2.38 / 432 | 1.67 / 131 | 1.68 / 113 | 1.01 | 0.98 (0.94–1.14) | 0.70 | 0.86 | yes |
| 320 | 80x80 | 8 | off | dense-plain;window | 21234 | 2.67 / 438 | 1.95 / 199 | 1.92 / 202 | 0.99 | 1.00 (0.87–1.04) | 0.72 | 1.01 | yes |

## Task C: element counts of yolo26n-seg.yaml

| nc | parameters (model summary) | state_dict elements (parameters + BN buffers) | BN layers |
|---|---|---|---|
| 1 | 3,053,055 | 3,073,909 | 134 |
| 2 | 3,053,510 | 3,074,364 | 134 |
| 80 | 3,126,280 | 3,147,710 | 134 |
