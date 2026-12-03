# RTX 5080 benchmark for ultralytics PR #27495

> **Work in progress.** The scripts are still being tidied into a one-command package. This folder will be updated,
> together with a rerun on the latest PR head.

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
| v3 | `47ff30051` | passes 2–3 |

## Results

| Folder | Content |
|---|---|
| `results/20261203-053052/` | pass 1: route check, per-call replay, sync profile, training A/B (main, pr, rec) |
| `results/20261203-060423/` | pass 2: adds v3 and synthetic per-call workloads |
| `results/20261203-062447/` | pass 3: adds the pre-#27435 arm, training A/B (orig, main, v3) |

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

`shims/polars/` is a small stand-in, used only when the environment has no polars.
