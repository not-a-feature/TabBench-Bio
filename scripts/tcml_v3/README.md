# TCML Clean-Slate v3.0 Run Bundle

Standalone SLURM pipeline for a fresh TabBench-Bio v3.0 run on TCML with zero v2.0 carryover.

## Clean-Slate Guarantees

- Requires a brand-new, non-existent run directory (`RUN_ROOT`, atomically claimed at submit time) containing fresh `.venvs/`, `.cache/`, `control/jobs.json`, `results/split_manifest.json`, and `results/results.sqlite`.
- Builds every environment fresh via `uv` from v3.0 `environments/*.txt` (zero AutoGluon in peer venvs; `AUTOGLUON` stays isolated in `environments/autogluon.txt`).
- Freezes `split_manifest.json` from `cap_25000` (a full-sample capped cell covering every enabled dataset, including `gp-maize-FT` and `gp-switchgrass-HT`), then pre-populates `DUMMY` across all 28 cells.
- Uses the full 28-cell grid (`configs/grid_sweep_all.json`) plus all tuned grids (`configs/models/*_tuned.json`) with a uniform 3600 s (1 h) per-split time limit across all models, including `AUTOGLUON`.
- Shards `AUTOGLUON` (5 folds x 4 dataset shards = 20 tasks/cell) and all large-sample cells (`n_train >= 500` or full, 5 folds x 3 dataset shards = 15 tasks/cell), chaining <= 1000-index SLURM array chunks via `afterany` so global concurrency never exceeds `--max-cpu-concurrent` / `--max-gpu-concurrent`. Small-sample cells (`n_train <= 200`) run in a single task per `(cell, model)`.
- Never reads, copies, or merges any v2.0 database, legacy cache, or archived venv.

## SLURM Topology

- Resource allocation: `--nodes=1 --ntasks=1 --cpus-per-task=16 --mem=80G`
- CPU partition: `--partition=day`
- GPU partition: `--partition=L40Sday --account=l40s --gres=gpu:L40S:1`
- Dependency chain: `tbb-v3-env -> tbb-v3-prep -> tbb-v3-smoke -> (tbb-v3-cpu & tbb-v3-gpu) -> tbb-v3-finalize` (all dependent jobs use `--kill-on-invalid-dep=yes`)

## Usage

Dry-run first from the repository root on the TCML login node:

```bash
bash scripts/tcml_v3/submit.sh --run-root /scratch/$USER/tabbench-bio-v3 --dry-run
```

Submit the full clean-slate pipeline:

```bash
bash scripts/tcml_v3/submit.sh --run-root /scratch/$USER/tabbench-bio-v3
```

Resume an interrupted v3.0 run (if any task fails or times out, `--kill-on-invalid-dep=yes` cancels `finalize` while completed jobs retain `control/done/*.done` markers; `--resume` skips completed jobs/units and resubmits remaining work plus `finalize`):

```bash
bash scripts/tcml_v3/submit.sh --run-root /scratch/$USER/tabbench-bio-v3 --resume
```
