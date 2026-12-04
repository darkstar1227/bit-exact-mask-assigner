# Pass 10: every paper measurement of the final file on the RTX 5080 (2026-12-04)

- final = `code/pair_overlaps_patch.py` sha256 eb84ad6ce01aa76d (port of PR #27495 commit 5651bdbf2);
  prev = d0a500d3ec1223e2 (file of the 2026-12-02 tables); original = Ultralytics 8.4.220; #27435 = 8.4.220 + one-line fix
  (tal.py = 8.4.226's). torch 2.7.1+cu128, RTX 5080 16 GB. Scripts: `master10.sh`, `prep10.sh`
  (copies in `experiments/exactness-port-2026-12-04/pass10-bundle/`).
- Run 2026-12-03T18:19:14Z to 19:30:37Z; every stage rc=0; the GPU was idle at each stage gate (`logs/master10.log`,
  `logs/gpu_10s.log`). COCO val2017 subsets identical to the GB10 run (`subsets.json`).
- Not copied: tree copies, weights, data lists, tensor dumps, run weights (kept on the 5080).
  Paths sanitized to `<HOME>` / `<VENV>`.

- The `note` fields in `logs/env_base.json` and `logs/env_fix.json` are stale text inherited from the GB10 script.
  Their claims of shared GPU jobs and unified CPU/GPU memory do not describe this RTX 5080 run. The GPU was idle at
  every stage gate, as recorded in `logs/master10.log` and `logs/gpu_10s.log`; the archival JSON fields are retained.

## Caveats found in the logs (must be reflected wherever these numbers are used)

1. Ultralytics' automatic out-of-memory recovery changed the batch of three COCO per-call capture settings
   (the setting name keeps the requested batch; the captured calls carry their real `bs`):
   - `pc_m_640_b16_amp0`: training retried at batch 8 (calls bs 8 / 16 for validation), so it duplicates
     `pc_m_640_b8_amp0` in shape;
   - `pc_n_1280_b16_amp1`: the assigner first fell back to one image at a time (16 calls with bs 1), then training
     retried at batch 8;
   - `pc_m_1280_b8_amp1`: training retried at batch 4.
   The speed and end-to-end stages had no out-of-memory event.
2. The index-buffer budget (`_index_bits`, from free memory) was below 2^27 on some calls on the 16 GB card:
   2^25 or 2^23 in `pc_m_1280_b8_amp1`, `pc_m_640_b16_amp1`, `pc_n_1280_b8_amp0`, `pc_n_1280_b16_amp1`,
   `pc_s_640_b16_amp0`. Every captured call still matched the original bit for bit (`eq_patch`, `eq_fix` all true).
3. Host syncs per call (`coco/sync_counts.json`): original 5, #27435 5, final 5 on every route; prev 6 (dense),
   7 to 14 (row block), 6 to 14 (window).

## Decision for the paper tables (author, 2026-12-04)

- `m 640 FP32` and `n 1280 AMP`: report batch 8 only (`pc_m_640_b8_amp0`, `pc_n_1280_b8_amp1`); state that batch 16
  could not run on the 16 GB card (out of memory). `pc_m_640_b16_amp0` and `pc_n_1280_b16_amp1` are not used.
- `m 1280 AMP`: batch 8 itself ran out of memory; the capture's calls are real batch-4 calls (training bs 4,
  validation bs 8), so it is reported as batch 4 with the note that batch 8 ran out of memory.
