# RTX 5080 benchmark for ultralytics PR #27495

Current PR head: `5651bdbf2` (arm `v3` in passes 8 and 9). Passes 1–3 measured earlier heads and are kept as run.

This folder holds the measurements requested in the PR review. The setup is the same as the maintainer's RTX PRO 6000
run: YOLO26n-seg, COCO128-seg, imgsz 640, batch 8, AMP on and off. It records:

- the route of every call (dense, row-block or crop-window);
- a profile of the host synchronizations;
- a real `yolo segment train` comparison: `main` against the PR, with s/it and peak GPU memory.

Every timed call is checked bit for bit against `main`.

## Arms

Only `ultralytics/utils/tal.py` differs between arms. The rest of the tree is `main` at `d0a5f0415` (8.4.225).

| Arm | `tal.py` from | Used in |
|---|---|---|
| orig | `abbb1d5f6`, before the #27435 memory fix | pass 3 |
| main | `d0a5f0415` | all passes |
| pr | `e50a0adc9`, PR head at the time of the review | passes 1–2 |
| rec | a sync-reduced prototype of the PR | passes 1–2 |
| v3 | `47ff30051` in passes 2–3; `5651bdbf2` (current head) in passes 8–9 and SpaceNet 7 | passes 2–3, 8–9, SN7 |

## Results

| Folder | Content |
|---|---|
| `results/20261203-053052/` | pass 1: route check, per-call replay, sync profile, training A/B (main, pr, rec) |
| `results/20261203-060423/` | pass 2: adds v3 and synthetic per-call workloads |
| `results/20261203-062447/` | pass 3: adds the pre-#27435 arm, training A/B (orig, main, v3) |
| `results/pass8-coco-20261203-163809/` | pass 8, current head: route check, per-call replay, sync profile, synthetic workloads, training A/B (main, v3) |
| `results/pass9-20261203-174213/` | pass 9, current head: per-call peak memory and route of every training and validation-loss call in one epoch (`peak_amp0.json`, `peak_amp1.json`) |
| `results/pass11-20261204-115146/` | pass 11, current head: pass 9 rerun with the image file names of each call's batch (`files` in every row of `peak_amp0.json`, `peak_amp1.json`); same peaks as pass 9 (FP32 `main` 658.6 MiB, AMP 531.9 MiB, validation batch 3); `run11.sh` is the run script |
| `results/sn7-tiles512-20261203-164550/` | SpaceNet 7 buildings, 512 px tiles, batch 4, current head: same steps as pass 8 |

Each folder has a `tables.md` summary, the raw JSON, `env.json` and logs. Training runs keep their `args.yaml` and
`results.csv`. Model checkpoints and captured tensors (`*.pt`) are left out because of their size.

`SETTINGS.md` lists the hardware, software versions, the full training arguments and every measurement setting.

Local paths in the logs are replaced with `<HOME>` and `<VENV>`.

## Scripts

`scripts/run_all.sh` runs the plan step by step. Pass the python interpreter with `PY=<venv>/bin/python`, and select
steps with `STEPS` and arms with `ARMS`. The arm files are the `tal.py` of the commits above.

- `capture.py`: saves the inputs of real training calls.
- `percall_replay.py`: times the captured calls.
- `profile_calls.py`: counts the synchronizations of each call.
- `synth_percall.py`: times the synthetic workloads (generator in `synth.py`).
- `train_ab.py` and `train_worker.py`: the training A/B.
- `summarize.py`: builds `tables.md`.
- `peak_in_training.py`: pass 9. Runs one epoch with the validation-loss calls; in every call it runs each arm on the
  same inputs and records the peak extra memory, the route and the batch, with the image file names of the batch
  (pass 11; validation batches are fixed, so a peak call can be matched across machines). Example:
  `PYTHONPATH=<main tree>:scripts python scripts/peak_in_training.py --data coco128-seg.yaml --weights yolo26n-seg.pt --amp 0 --arms main,v3 --out peak_amp0.json`
  (arm files: `arms/tal_main.py`, `arms/tal_v3.py`, and `arms/tal_v3_routes.py` from `make_route_tal.py`, used only for the route labels).
- `sn7_convert.py`, `sn7_stats.py`: build the SpaceNet 7 YOLO dataset and its label statistics (`sn7/`; see `SETTINGS.md`).
  SpaceNet 7 is CC BY-SA 4.0 (Van Etten et al., CVPR 2021); the images are not included here.
- `bundle.sh`: assembles the arm files and trees used by `run_all.sh`.

`shims/polars/` is a small stand-in, used only when the environment has no polars.
