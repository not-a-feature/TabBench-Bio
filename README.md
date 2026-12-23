# <img src="https://tabbench-bio.eu/assets/favicon.svg" alt="TabBench-Bio logo" width="24" height="24"> TabBench-Bio

[Website](https://tabbench-bio.eu) · [GitHub](https://github.com/not-a-feature/TabBench-Bio)

TabBench-Bio benchmarks machine learning on biological tables, from high-dimensional
gene-expression and methylation data to hospital records. It downloads datasets, fixes the
train/test splits, fits models and ranks their predictions using fold-level Elo.
The [full configuration](docs/datasets.md) covers 41 classification and 16 regression
tasks. The [clinical extension](docs/clinical.md) contributes nine classification tasks
and three regression tasks, each with five prespecified groups. The AML task predicts
ex vivo cytarabine sensitivity and the glioblastoma task predicts overall survival
capped at 24 months. Both appear under Gene expression and Clinical.
Clinical is a separate filter alongside the original modalities. Each clinical task appears
in both relevant bars of the composition chart and counts once in the overall benchmark.

This repository contains the package and experiment definitions. The
[published website](https://tabbench-bio.eu) is served via GitHub Pages from
[TabBench-Bio-website](https://github.com/not-a-feature/TabBench-Bio-website).
The website / benchmark results were computed using one NVIDIA L40S with 48 GB VRAM, 16 CPU cores and 80 GB RAM per model.

## Install

Use Python 3.13:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install tabbench-bio
```

For development, use `uv pip install -e .` from a source checkout.
Dataset-loading dependencies are included by default.
Missing datasets download automatically. For preterm birth, [configure Dryad access](docs/clinical.md#dryad-access)
or supply the three verified files. Custom estimators need no AutoGluon or CUDA.

## Benchmark your model

Define `create_model(task)` in `my_model.py`, returning a cloneable scikit-learn
classifier or regressor. See the [SVM example](https://github.com/not-a-feature/TabBench-Bio/blob/main/benchmark_my_model/my_model.py).

```bash
tabbench-bio evaluate --model my_model.py --task overall
```

By default, evaluation uses the GitHub release matching the installed package
version, or the nearest older release with `results.sqlite`. Use `--baseline 1.4.0`
for a specific release, `--baseline latest` for GitHub's latest release, or pass a
local SQLite path. Evaluation uses the selected database's frozen folds. It writes
`my_model_results/report/report.html`, Elo plots and CSV metrics.
See [Benchmark my model](https://github.com/not-a-feature/TabBench-Bio/blob/main/benchmark_my_model/README.md) for options.

## Datasets and models

The [dataset registry](https://github.com/not-a-feature/TabBench-Bio/blob/main/src/tabbench_bio/bio/data/bio_datasets.json) gives each task a
stable `bio_id`. Edit it to add datasets from a supported source, or set
`TABBENCH_BIO_DATASETS` to your own registry file. A run config selects tasks through
`datasets_classification` and `datasets_regression`. Default grids use `null` for
both selections, expanding the enabled, curated tasks in this registry by task
type. There are no separate default dataset rosters to maintain. Explicit lists
still select subsets, and each run freezes its resolved dataset IDs.

Missing datasets download automatically and are cached. Curated embedding tables
come from checksum-verified Parquet assets in the
[GitHub Release](https://github.com/not-a-feature/TabBench-Bio/releases/tag/v1.1.0).
Kaggle requires `~/.kaggle/kaggle.json`.
Use `--cache-dir` to select the cache or `TABBENCH_BIO_LOCAL_DIR` for local tables.
The [contributor guide](https://github.com/not-a-feature/TabBench-Bio/blob/main/CONTRIBUTING.md#adding-a-dataset) explains how to add and check a dataset.

The [model roster](https://github.com/not-a-feature/TabBench-Bio/blob/main/configs/models/all.json) includes linear models, trees, neural
networks and tabular foundation models. `DUMMY` provides a constant baseline, and
Random Forest anchors Elo at 1000. Public model metadata lives in
`configs/model_metadata.json`. New adapters need an `ExecutionSpec` in
`src/tabbench_bio/model_registry.py`, including their environment profile.

## Merge results and build the website

Combine a new model run with an existing database:

```bash
uv run --no-sync tabbench-bio merge results.sqlite results/my_model/results.sqlite \
  --output results/combined/results.sqlite
```

The output path must be new. The merge checks cell settings and held-out targets,
removes duplicate attempts and leaves both inputs unchanged. It also accepts result
directories containing writer databases.

The `website/` submodule tracks `TabBench-Bio-website`'s `main` branch. Initialise and update it
before building from the repository root:

```bash
git submodule update --init website
git -C website switch main
git -C website pull --ff-only
uv run --no-sync tabbench-bio leaderboard results/combined/results.sqlite --workers 4
python -m http.server 8000 --directory website
```

Open `http://localhost:8000/`. The build writes the dashboard, model cards, dataset
pages and JSON data to `website/`. Per-cell PNG plots and CSV tables go in the
Git-ignored `website/local/` directory. It generates no per-cell HTML reports or SVGs.
Use `--out preview` to build elsewhere.

The input database stays read-only. Building needs no raw datasets, GPU or LaTeX,
and publishes nothing automatically. See the
[model guide](https://github.com/not-a-feature/TabBench-Bio/blob/main/benchmark_my_model/INTEGRATION.md#merge-and-generate-plots) for publishing
and cache settings. The released database and SHA-256 checksum are listed in the
[artifact browser](https://tabbench-bio.eu/artifacts.html).

### Add external results

Use `--external-sqlite` for a submitted SQLite file or `--external-evaluation`
for a folder created by `tabbench-bio evaluate`. Repeat either flag to add more
models. To update an existing site built from the same main database, use
`--external-only`.

```bash
tabbench-bio leaderboard results.sqlite --external-sqlite external.sql --external-only --out website
```

The leaderboard compares models on shared classification folds at the reference
setting. Use **Advanced options → Hide external models** to return to the
standard ranking. External results are distributed with the GitHub release.

## Generate a model report

Generate a leaderboard overview and one HTML report per dataset modality from scored folds:

```sh
tabbench-bio report --evaluation my_model_results
tabbench-bio report --database results/combined/results.sqlite --model MYMODEL --workers 4
```

Open `report.html` under `my_model_results/category-report/` or
`results/model-reports/mymodel/`, respectively. Use `--output` to choose a directory.
The command uses existing results and can run independently of the website build.

Repeat `--cell` to restrict the database input to particular cells.

## Read a leaderboard

Load a published SQLite bundle in Python:

```python
from tabbench_bio import Leaderboard

sqlite_path = "results.sqlite"
print(Leaderboard.sqlite_cells(sqlite_path))
leaderboard = Leaderboard.from_sqlite(sqlite_path, cell="cap_10000_n100")
print(leaderboard.rank())
```

Or print one cell and export its plot and table:

```bash
uv run --no-sync tabbench-bio leaderboard --sqlite results.sqlite \
  --cell cap_10000_n100 --plot --csv leaderboard.csv
```

`rank()`, the terminal summary and plots use Bradley-Terry Elo from matching
cross-validation folds. Each fold has weight `1 / target_fold_count`, and the 95%
intervals resample whole targets. The default is 2,000 bootstrap rounds, matching the
paper. Normalised `Score` and fold means are descriptive summaries.

Strict results use recorded DUMMY metrics for failed fits and omit incomplete
model-target fold sets. Elo needs RF and at least one comparable model.
The website also provides adaptive and conditional views, explained in the model guide.
Use `--task` to select classification or regression.

For direct SQLite queries, `attempts.record_json` contains the timing, resource,
and failure summary. For example, use `json_extract(record_json, '$.train_time_s')`
to read fit time. The complete attempt record, including tuning trials, is stored
in `attempts.record_zlib` as zlib-compressed UTF-8 JSON. TabBench-Bio reads it automatically.
The artifact columns `prediction_hash`, `probability_hash`, and `ground_truth_hash`
reference the BLAKE2b-128 keys in `blobs.hash`. The cell-level `config_hash` uses SHA-256.

## Caches

Dataset caches hold source downloads, assembled tables and prepared splits. Set
`cache_dir` in a run config or `TABBENCH_BIO_CACHE` for the biological dataset cache.

Website builds cache fold metrics in `<out>.cache/fold_metrics.sqlite` and Elo in
`data/dashboard.json`. Reuse the same output directory to avoid repeating work.
Changed inputs, calculation code or relevant settings invalidate cached results.
Completed metric batches survive an interrupted build. Elo is saved after a full build.
Keep the metric cache locally. Deleting it forces recalculation.

`--workers` controls both metric and Elo calculations. Progress bars show completed
folds and comparison pools, elapsed time and estimated time remaining.

## Tuned models

Define a tuned variant in a JSON model roster: choose a supported parent adapter,
give the variant its own key, and specify the candidate parameters. Selection
uses training data only, with search and refitting sharing the run's time budget.

```sh
tabbench-bio MY-MODEL-TUNED --model-config my_grid.json --output results/my-tuned-model
```

See [Add a tuned model](https://github.com/not-a-feature/TabBench-Bio/blob/main/benchmark_my_model/TUNING.md) for the JSON template and
[Run on a cluster](https://github.com/not-a-feature/TabBench-Bio/blob/main/benchmark_my_model/INTEGRATION.md#run-on-a-cluster) for batch execution.

## Licence

EUPL-1.2. See [LICENSE](https://github.com/not-a-feature/TabBench-Bio/blob/main/LICENSE). The vendored TabArena Elo helper retains Apache-2.0,
as recorded in [NOTICE](https://github.com/not-a-feature/TabBench-Bio/blob/main/NOTICE) and [its licence](https://github.com/not-a-feature/TabBench-Bio/blob/main/licenses/Apache-2.0.txt).
Datasets and models retain their providers' licences.

## Paper citation

Kreuer, J., Ouaari, S., Hellmig, J., Braitinger, J., and Pfeifer, N. (2027).
[TabBench-Bio: A Living Benchmark for Machine Learning on High-Dimensional Biomedical Tables](https://openreview.net/forum?id=DsF9dWgvpF).
The Fifteenth International Conference on Learning Representations (ICLR 2027).

[arXiv preprint](https://arxiv.org/abs/2609.07441)

## Agent skill for model selection

The [model-selection skill](https://github.com/not-a-feature/TabBench-Bio/blob/main/skills/biomedical-tabular-model-selection/SKILL.md) helps an
agent compare published results for a dataset's modality and feature/sample budgets,
including uncertainty, failures, cost and training-data overlap. Install it in a
compatible agent with:

```sh
npx skills add https://tabbench-bio.eu/skill.md
```

This downloads the Markdown skill. A browsing agent can also read the
[hosted version](https://tabbench-bio.eu/skill.md) directly.

### Search and agent discovery

Website builds render the dataset registry into HTML and generate `llms.txt`,
`robots.txt`, the sitemap and linked `WebSite` and `WebPage` metadata. Edit templates in `src/tabbench_bio/web/` and
the generators in `src/tabbench_bio/web_metadata.py` and `src/tabbench_bio/static_pages.py`;
rebuild before publishing the `website` submodule.

After publishing, submit `https://tabbench-bio.eu/sitemap.xml` in Google Search Console,
inspect the canonical homepage and request indexing. Check the rendered HTML and
structured data with Google's Rich Results Test. Monitor impressions and clicks for
tabular learning, biological data and biomedical benchmark queries in Search Console;
code changes alone cannot establish why a page ranks poorly or guarantee rankings.
Keep the canonical website linked from the paper, repository and relevant project profiles.

### Dataset cache consistency

The loader checks the registry task against the returned dataset and its observed
targets before caching and on raw cache reads. Binary tasks require two classes,
multiclass tasks at least three, and regression tasks finite numeric values.
Missing labels and unused categorical levels do not count as classes.

Raw dataset caches record a SHA-256 fingerprint of data-affecting registry fields
and the loader version. A mismatch, including an older cache without a fingerprint,
stops loading. Review the registry change, then explicitly refresh that dataset with
`load_bio_dataset(bio_id, cache_dir=..., force_refetch=True)`. Processed split cache
paths include the same fingerprints in per-dataset directories. `split_params.json`
records shared split settings; each directory has its own `dataset_spec.json`.
Raw cache files are replaced atomically. Increment `LOADER_CACHE_VERSION` in
`bio/fingerprint.py` when loader changes alter matrices, labels or biological groups.
Raw fingerprints cover data-affecting fields, not descriptions or licences. Processed split
paths include the individual dataset fingerprint, so filtered runs reuse full-run splits.

### Check a checkout

Run `tabbench-bio doctor --cache-dir .cache` to check registered adapter files,
environment profiles, skill licences/copies, and existing
raw and processed dataset caches. Add `--results path/to/results.sqlite` to compare
the registry with the stored task assignments and pooled targets from complete
cross-validation runs. This check reads the database without modifying it.
Add `--site-dir website` to verify generated skill
assets. Add `--model RF` (repeatable) to test adapter importability in that model's
installed environment; without it, only adapter file presence is checked. The
command does not download data, fit models, or repair caches. Failures exit nonzero.
