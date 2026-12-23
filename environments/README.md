# Model environments

For a PyPI installation, run `tabbench-bio init my-benchmark` and change into that
directory to export these profiles. Exported profiles install the matching package
release. The commands below work from either that workspace or a source checkout.
Outside a workspace, the model command uses the active interpreter. Pass
`--python /path/to/python` to select another installed model environment explicitly.

Each registered model selects an `environment` profile. The profile's requirements
live in `environments/<profile>.txt`, and its installed Python environment lives in
`.venvs/<profile>/`. Compatible models can share one profile.

| Profile | Models |
|---|---|
| `standard` | Peer model roster except TabPFN 3.5 and standalone TFM profiles, using the `full` extra (no AutoGluon) |
| `autogluon` | Optional `AUTOGLUON` AutoML reference only |
| `tabpfn35` | TabPFN 3.5, using its separate extra |
| `firepfn` | FirePFN, with its pinned source revision and checkpoint checksum |
| `causilo15` | Causilo 1.5.1, with four estimators for classification and eight for regression |
| `geneicl` | GeneICL 1.1.0, with its bundled task-specific seed-0 checkpoints |
| `lightpfn` | LightPFN 1.5.1, with its pinned classification and regression checkpoints |
| `lightpfn2` | LightPFN 2.0.2, with its pinned classification and regression checkpoints (`max_features=None`) |
| `lattice` | Lattice v1.0.1 (`hachure-lattice`), with pinned source and checkpoint revisions |
| `tabsil` | TabSil 1.5 (`tabsil==0.2.3`), with its pinned shared `aiden-jeon/tabsil-1-5` checkpoint |
| `exaone15` | EXAONE Tabular 1.5 Base, with pinned classification and regression checkpoints (Linux and CUDA) |
| `iltm` | iLTM (`iltm==0.1.8`), with its released default `xgbrconcat` checkpoint |
| `kumo` | Kumo Tabular Medium and Large, with `structured-data-models==0.3.0` and pinned checkpoint revision |
| `seldon` | Seldon and Seldon-Mini, with `neuralk-oss==0.4.0` and pinned checkpoint revisions |
| `ftfm` | FTFM-1, with pinned upstream source and checkpoint revisions |
| `tabomics` | TabOmics v2.5, with pinned upstream source and checkpoint revisions |

The model registry in `src/tabbench_bio/model_registry.py` declares these assignments.
The roster in `configs/models/all.json` selects benchmark models; explicit per-run
environment and device overrides remain supported. TabPFN-Wide and TabPFN 3.5 require
different versions of the `tabpfn` package, so they use separate profiles.

Install a profile from the repository root, replacing `standard` with its name:

```bash
uv venv .venvs/standard --python 3.13
uv pip install --python .venvs/standard/bin/python -r environments/standard.txt
```

On Windows, use `.venvs/standard/Scripts/python.exe` in the install command.
Create the environment on each machine where you run models. Virtual environments
are ignored by Git and should not be copied between machines.

Keep the core `.venv` active and run `tabbench-bio MODELKEY`. The command selects the
model's environment automatically. The generic Slurm launcher uses the same command.
Missing profiles or environments stop the run before fitting. No packages are
installed automatically.

Requirements files are not complete dependency locks. Keep installed environments
unchanged during a run and its resumes. The runner records the profile and interpreter
path, but does not compare installed package versions when resuming.

The lower-level `tabbench-bio run`, feature-sweep script and standalone scikit-learn
helper use the interpreter that launches them. They do not switch profiles.
Database merging and leaderboard generation need only the core environment.

To add a model, follow the [integration guide](../benchmark_my_model/INTEGRATION.md).

`EXAONE-TABULAR-1.5` uses LG AI Research's [Base preset](https://github.com/LGAI-Research/EXAONE-Tabular/tree/4e9b5fba73cf1bd3832cb93a9552b46a3448921a)
on Linux with the native PyTorch CUDA allocator. The benchmark passes the full feature
matrix for each cell. Each of the 32 members selects up to 500 processed columns.
The adapter checks the SHA-256 digest of each [checkpoint](https://huggingface.co/LG-AI-Research/EXAONE-Tabular/tree/cc9242c2aaec27ebe0aea5cf6016260bd4e976a3/v1.5).
The [weight license](https://huggingface.co/LG-AI-Research/EXAONE-Tabular/blob/cc9242c2aaec27ebe0aea5cf6016260bd4e976a3/LICENSE)
limits use to non-commercial research and education. Credit LG AI Research and
cite the model name and version when reporting results.

`KUMO-TABULAR-LARGE` is a tabular foundation model using the Large checkpoint (`sdm 0.3.0`,
`nvidia/Kumo-Tabular` commit `b2f5a9d6` / `v1.0.1`), eight sequential ensemble members
(`estimator_batch_size=1`), and uncached `KumoTabular` forward inference (`ICLModel.forward`,
avoiding multi-hundred-GiB KV caches on wide cells). Its internal 500-column selection is
removed; the benchmark's feature cells still apply. Other released preprocessing remains
unchanged. Code is Apache-2.0; weights are OpenMDW-1.1. Run with
`tabbench-bio KUMO-TABULAR-LARGE` after installing the `kumo` profile.

`FTFM` uses the released [FTFM-1](https://github.com/machinelearningnuremberg/ftfm-official)
classification checkpoint across the full grid, with the same eight estimators,
seed 42 and sequential views (`view_batch_size=1`).

`SELDON` and `SELDON-MINI` use the `seldon` profile for classification and regression.
Accept the [Seldon](https://huggingface.co/Neuralk-AI/seldon) and
[Seldon-Mini](https://huggingface.co/Neuralk-AI/seldon-mini) weight terms and run
`hf auth login`, then `tabbench-bio SELDON` or `tabbench-bio SELDON-MINI`.

`GENEICL` uses [GeneICL 1.1.0](https://github.com/BoevaLab/GeneICL)'s task-specific
seed-0 checkpoints (`C20RFbal_s0.pt` for classification, `R20RFs20Yv_s0.pt` for regression)
with default `inference="normal"` (and native one-vs-rest for >10 classes). The pinned package
release also pins the bundled weights. The PyPI package avoids upstream benchmark filenames
that are invalid on Windows. The adapter verifies each seed-0 checkpoint's SHA-256 before
loading it. Its imputation, standardization and PCA use training rows only; categorical
columns are ordinal-encoded using training categories, with unseen categories treated
as missing. There is no fixed input
feature cap because GeneICL reduces features internally with PCA. Survival is outside
the benchmark's task interface.

GeneICL was pretrained on synthetic bulk transcriptomics and expects log1p-CPM
expression values. The adapter uses each benchmark dataset's existing values without
applying a counts transformation, including on other modalities. Interpret those
results as transfer beyond the model's intended input domain. Code and bundled weights
are MIT licensed.

Install and run on PowerShell:

```powershell
uv venv .venvs/geneicl --python 3.13
uv pip install --python .venvs/geneicl/Scripts/python.exe -r environments/geneicl.txt
tabbench-bio GENEICL
```

Use `--full-grid` for all cells, or `--device cpu` for explicit CPU execution.

`LIGHTPFN` runs [LightPFN 1.5.1](https://github.com/GioOtto/LightPFN) for classification
and regression with the released defaults and pinned weights. Install the `lightpfn`
profile, then run `tabbench-bio LIGHTPFN`; add `--device cpu` to use the CPU.
The regular feature limit is 500, and classification supports up to 10 classes.

`LATTICE` uses the released [Lattice](https://huggingface.co/hachure-ai/Lattice) checkpoints
for classification and regression with the default eight-member ensemble. Each member
uses up to 500 processed columns for classification and 1,000 for regression.
The code is Apache-2.0 and the weights are CC BY-NC 4.0. Install the `lattice`
profile, then run `tabbench-bio LATTICE`. Add `--device cpu` for CPU inference.

`TABOMICS-8E` runs [TabOmics v2.5](https://github.com/lbotecur/tabomics) for
classification with its eight-member ensemble and no feature cap.
Install the `tabomics` profile, then run `tabbench-bio TABOMICS-8E --full-grid`.
Tasks with more than 10 classes are skipped. Upstream preprocessing learns column
types and categorical codes from training rows only. The source pin fixes the
checkpoint revision and verifies its SHA-256. Private weights require Hugging Face
access and `hf auth login` before running. Code is GPL-3.0-or-later.
