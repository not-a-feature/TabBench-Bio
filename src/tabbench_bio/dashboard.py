"""Website dashboard exports computed from fold-level SQLite results."""

from __future__ import annotations

import concurrent.futures
import hashlib
import inspect
import json
import math
import re
import shutil
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from tabbench_bio.dashboard_data import (
    dataset_metadata,
    modality_memberships,
    progress_summary,
    read_inputs,
)
from tabbench_bio.elo import DEFAULT_N_BOOT, compute_elo, fold_scores
from tabbench_bio.external_results import (
    clear_external_comparison,
    load_external_evaluations,
    write_external_comparison,
)
from tabbench_bio.io_utils import atomic_write_json, read_lf_bytes, sha256_file
from tabbench_bio.model_metadata import (
    hidden_model_ids,
    load_model_catalog,
)
from tabbench_bio.model_registry import (
    MODEL_CATEGORY as MODEL_CATEGORY,
)
from tabbench_bio.model_registry import (
    MODEL_DISPLAY as MODEL_DISPLAY,
)
from tabbench_bio.releases import LATEST_RESULTS_URL
from tabbench_bio.resources import resource_root
from tabbench_bio.seeds import get_seeds
from tabbench_bio.social_preview import write_social_preview
from tabbench_bio.web_metadata import write_agent_metadata, write_artifacts, write_home_summary

PACKAGE_ROOT = Path(__file__).parent
DOMAIN_ELO_IMPLEMENTATION_FILES = (
    PACKAGE_ROOT / "elo.py",
    PACKAGE_ROOT / "_vendor" / "tabarena_elo_utils.py",
)


CATEGORY_COLORS = {
    "Traditional ML": "#2563eb",
    "Tree-based": "#059669",
    "Gradient Boosting": "#d97706",
    "Deep Learning": "#dc2626",
    "Tabular Foundation": "#7c3aed",
    "External evaluation": "#7357a8",
    "AutoML": "#111827",
    "Baseline": "#9ca3af",
}


ELO_METRICS = (
    "f1_macro",
    "matthews_corrcoef",
    "balanced_accuracy",
    "roc_auc",
)


DOMAIN_ELO_DEPENDENCIES = ("numpy", "pandas", "scikit-learn", "scipy")


DOMAIN_ELO_OUTPUT_FIELDS = (
    "cell",
    "cell_label",
    "domain",
    "metric",
    "model_id",
    "Elo",
    "Elo_lo",
    "Elo_hi",
    "n_targets",
)


CELL_RE = re.compile(r"^cap_(full|\d+)(?:_n(\d+))?$")
DASHBOARD_SCHEMA_VERSION = 12


def write_json(path: Path, payload: object) -> None:
    atomic_write_json(path, clean_json(payload), indent=None)


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    return None if pd.isna(value) else value


DISPLAY_FLOAT_FIELDS = {
    "f1_macro",
    "balanced_accuracy",
    "matthews_corrcoef",
    "roc_auc",
    "rmse",
    "r2",
    "mae",
    "fraction",
    "matrix",
    "train_time_s",
    "inference_time_s",
    "total_time_s",
}


def compact_dashboard_values(value, field="", models=None):
    """Round display measurements and store model metadata only in the registry."""
    if models is None:
        models = value["models"] if isinstance(value, dict) and "models" in value else {}
    if isinstance(value, dict):
        metadata = models[value["model_id"]] if "model_id" in value else {}
        for key in value.keys() & metadata.keys():
            assert value[key] == metadata[key], (value["model_id"], key)
        return {
            key: compact_dashboard_values(item, key, models)
            for key, item in value.items()
            if key not in metadata
        }
    if isinstance(value, (list, tuple)):
        return [compact_dashboard_values(item, field, models) for item in value]
    if isinstance(value, float) and field in DISPLAY_FLOAT_FIELDS and pd.notna(value):
        return float(format(value, ".6g"))
    return value


PACKED_TABLES = ("domain_elo", "cost_grid", "regression_cost_grid", "pooled_cost_grid")


def pack_tables(view: dict) -> dict:
    view = dict(view)
    for key in PACKED_TABLES:
        rows = view.get(key)
        if rows and all(row.keys() == rows[0].keys() for row in rows):
            columns = list(rows[0])
            view[key] = {
                "columns": columns,
                "rows": [[row[column] for column in columns] for row in rows],
            }
    return view


def unpack_tables(view: dict) -> dict:
    return {
        key: [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]
        if key in PACKED_TABLES and isinstance(table, dict)
        else table
        for key, table in view.items()
    }


def write_data_asset(directory: Path, name: str, payload: dict) -> str:
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    filename = f"{name}-{digest}.json"
    write_json(directory / filename, payload)
    return f"data/{filename}"


def write_dashboard_payload(path: Path, dashboard: dict) -> None:
    """Publish primary data plus content-addressed sensitivity files."""
    payload = compact_dashboard_values(
        {
            key: value
            for key, value in dashboard.items()
            if key not in dashboard["analysis_views"]["strict"]
        }
    )
    payload["schema_version"] = DASHBOARD_SCHEMA_VERSION
    payload["analysis_view_files"] = {}
    for name in ("adaptive", "conditional"):
        view = pack_tables(payload["analysis_views"].pop(name))
        payload["analysis_view_files"][name] = write_data_asset(
            path.parent, f"analysis-{name}", view
        )
    strict = payload["analysis_views"]["strict"]
    payload["analysis_views"]["strict"] = pack_tables(strict)
    write_json(path, payload)

    home = {key: payload[key] for key in ("meta", "progress", "models", "analysis_view_files")}
    home["datasets"] = [
        {key: row[key] for key in ("task", "problem_type", "modality", "modalities") if key in row}
        for row in payload["datasets"]
    ]
    home["cv_folds"] = max(
        (model["folds"] for row in payload["datasets"] for model in row["performance"]["models"]),
        default=0,
    )
    home["analysis_views"] = {"strict": {"reference": strict["reference"]}}
    home["strict_chart_file"] = write_data_asset(
        path.parent,
        "home-charts",
        pack_tables(
            {
                key: strict[key]
                for key in (
                    "cell_options",
                    "reference",
                    "domains",
                    "elo_metrics",
                    *PACKED_TABLES,
                    "rank_correlations",
                )
            }
        ),
    )
    write_json(path.parent / "home.json", home)

    model_pages = {
        "meta": payload["meta"],
        "models": payload["models"],
        "domains": strict["domains"],
        "cell_options": strict["cell_options"],
        "reference": strict["reference"],
        "failure_domains": list(
            dict.fromkeys(row["modality"] for row in payload["failure_summary"])
        ),
        "model_files": {},
    }
    if any(row.get("clinical") for row in payload["failure_summary"]):
        model_pages["failure_domains"].append("Clinical")
        model_pages["failure_domains"].sort()
    by_model = {
        model: {"domain_elo": [], "model_card_coverage": [], "failure_summary": []}
        for model in payload["models"]
    }
    for field, rows in (
        ("domain_elo", (row for row in strict["domain_elo"] if row["metric"] == "f1_macro")),
        ("model_card_coverage", strict["model_card_coverage"]),
        ("failure_summary", payload["failure_summary"]),
    ):
        for row in rows:
            by_model[row["model_id"]][field].append(row)
    for model, detail in by_model.items():
        model_pages["model_files"][model] = write_data_asset(
            path.parent, "model-detail", pack_tables(detail)
        )
    write_json(path.parent / "model-pages.json", model_pages)

    active = {
        Path(relative).name
        for relative in (
            *payload["analysis_view_files"].values(),
            home["strict_chart_file"],
            *model_pages["model_files"].values(),
        )
    }
    for previous in path.parent.glob("*.json"):
        if (
            re.fullmatch(
                r"(analysis-adaptive|analysis-conditional|home-charts|model-detail)-[0-9a-f]{16}\.json",
                previous.name,
            )
            and previous.name not in active
        ):
            previous.unlink()


def load_model_registry(configs=()) -> dict[str, dict]:
    registry = load_model_catalog(resource_root())
    frozen_tuning = {}
    for config in configs:
        if "model_tuning" not in config:
            continue
        for key, spec in config["model_tuning"].items():
            if key in registry:
                assert registry[key]["base_model"] == spec["base_model"], (
                    f"Conflicting tuning parent: {key}"
                )
            else:
                registry[key] = {
                    "key": key,
                    "base_model": spec["base_model"],
                    "source_url": registry[spec["base_model"]]["source_url"],
                }
            tuning = {name: value for name, value in spec.items() if name != "base_model"}
            if "autogluon_time_limit" in config:
                tuning["budget_seconds"] = config["autogluon_time_limit"]
            assert key not in frozen_tuning or frozen_tuning[key] == tuning, (
                f"Conflicting frozen tuning configuration: {key}"
            )
            frozen_tuning[key] = tuning
            registry[key]["tuning"] = tuning
    return registry


def model_meta(model_id: str, registry: dict[str, dict]) -> dict[str, object]:
    entry = registry[model_id] if model_id in registry else {"source_url": None}
    parent = entry["base_model"] if "base_model" in entry else None
    family_id = parent or model_id
    parent_entry = registry[parent] if parent in registry else {}
    metadata = {**parent_entry, **entry}
    category = metadata.get("category", "Custom")
    display = entry.get(
        "display",
        f"{parent_entry.get('display', family_id)} (tuned)" if parent else model_id,
    )
    return {
        "id": model_id,
        "display": display,
        "tuned_from": parent,
        "classification_only": tuple(metadata.get("supported_tasks", ())) == ("classification",),
        "source_url": entry["source_url"],
        "description": entry.get("description", parent_entry.get("description")),
        "tuning": entry["tuning"] if "tuning" in entry else None,
        "category": category,
        "color": CATEGORY_COLORS[category] if category in CATEGORY_COLORS else "#64748b",
        "regular_max_features": metadata.get("max_features"),
        "training_data_overlap": metadata.get("training_data_overlap", False),
    }


SOURCE_LABELS = {
    "chembl": "ChEMBL",
    "custom": "Custom",
    "fusionai": "FusionAI",
    "geo": "GEO",
    "geo_matrix": "GEO",
    "gp": "Genomic prediction",
    "kaggle": "Kaggle",
    "local": "Local",
    "metabolomics": "Metabolomics Workbench",
    "metagenomics": "MetaML",
    "mgnify": "MGnify",
    "moleculenet": "MoleculeNet",
    "openml": "OpenML",
    "tcga": "TCGA",
    "tdc": "TDC",
}


def dataset_source_url(source: str, fetch_id: str) -> str | None:
    source = source.lower()
    if source == "openml":
        return f"https://www.openml.org/search?type=data&sort=runs&id={fetch_id}&status=active"
    if source in {"geo", "geo_matrix"}:
        accession = fetch_id.split("@", maxsplit=1)[0]
        return f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession}"
    if source == "tcga":
        project = fetch_id.split("/", maxsplit=1)[0]
        return f"https://portal.gdc.cancer.gov/projects/{project}"
    if source == "mgnify":
        return f"https://www.ebi.ac.uk/metagenomics/studies/{fetch_id}"
    if source == "kaggle":
        return f"https://www.kaggle.com/datasets/{fetch_id}"
    if source == "metagenomics":
        return "https://github.com/segatalab/metaml"
    if source == "chembl":
        return f"https://www.ebi.ac.uk/chembl/explore/target/{fetch_id}"
    return None


def add_dataset_sources(dataset: dict) -> None:
    """Use repository names in the overview and study accessions on detail pages."""
    source = dataset["source"]
    fetch_id = dataset.pop("fetch_id")
    url = dataset["source_url"] or dataset_source_url(source, fetch_id)
    dataset["source_url"] = url
    if source in {"geo", "geo_matrix"}:
        dataset["source_links"] = {fetch_id.split("@", 1)[0]: url}
    if source != "clinical":
        dataset["repositories"] = {SOURCE_LABELS[source]: url}
    elif fetch_id in {"breast_pcr", "fibrosis", "crc"}:
        if fetch_id == "crc":
            label, database = "BioProject", "bioproject"
            term = " OR ".join(f"{acc}[Project Accession]" for acc in dataset["source_links"])
        else:
            label, database = "GEO", "gds"
            series = " OR ".join(f"{acc}[ACCN]" for acc in dataset["source_links"])
            term = f"({series}) AND gse[ETYP]"
        query = urlencode({"term": term})
        dataset["source_url"] = f"https://www.ncbi.nlm.nih.gov/{database}/?{query}"
        dataset["repositories"] = {label: dataset["source_url"]}
    elif fetch_id == "gbm":
        links = dataset["source_links"]
        dataset["repositories"] = {
            "TCGA": links["TCGA-GBM"],
            "CPTAC": links["CPTAC-3"],
            "CGGA": links["CGGA"],
            "cBioPortal": links["cBioPortal"],
        }
    elif fetch_id in {"icc", "aml"}:
        dataset["repositories"] = dataset["source_links"]
    elif fetch_id == "pdac":
        links = dataset["source_links"]
        dataset["repositories"] = {
            "TCGA": links["TCGA-PAAD"],
            "CPTAC": links["CPTAC-3"],
            "ICGC": "https://docs.icgc-argo.org/docs/data-access/icgc-25k-data",
            "GEO": links["GSE79668"],
        }
    else:
        label = {
            "gains": "PRIDE",
            "checkmate": "Metabolomics Workbench",
            "metastasis": "MetaGxBreast",
            "preterm": "Dryad",
            "kidney": "GEO",
            "eicu": "PhysioNet",
        }[fetch_id]
        dataset["repositories"] = {label: url}


def add_dataset_performance(
    datasets: list[dict[str, object]],
    models: dict[str, dict[str, str]],
    reference_cell: str,
    reference_label: str,
    classification: list[dict],
    regression: pd.DataFrame,
) -> None:
    classification_metrics = (
        ("f1_macro", "Macro-F1", "high"),
        ("matthews_corrcoef", "MCC", "high"),
        ("balanced_accuracy", "Balanced accuracy", "high"),
        ("roc_auc", "ROC-AUC", "high"),
    )
    regression_metrics = (
        ("rmse", "RMSE", "low"),
        ("mae", "MAE", "low"),
        ("r2", "R²", "high"),
    )
    reference_cap, reference_samples = parse_cell(reference_cell)

    def closest_cell(cells: set[str]) -> str:
        def distance(cell: str) -> tuple[float, float, float, float]:
            cap, samples = parse_cell(cell)
            return (
                0 if cap == reference_cap else 1,
                abs((cap or math.inf) - (reference_cap or math.inf)),
                0 if samples == reference_samples else 1,
                abs((samples or math.inf) - (reference_samples or math.inf)),
            )

        return min(cells, key=distance)

    def cell_label(cell: str) -> str:
        cap, samples = parse_cell(cell)
        cap_label = "all" if cap is None else f"{cap:,}"
        sample_label = "all" if samples is None else f"{samples:,}"
        return f"p={cap_label}, n={sample_label}"

    for dataset in datasets:
        is_classification = dataset["task"] == "Classification"
        metric_specs = classification_metrics if is_classification else regression_metrics
        dataset_id = str(dataset["dataset_id"])
        available_cells = (
            {str(row["cell"]) for row in classification if row["dataset"] == dataset_id}
            if is_classification
            else set(regression.loc[regression["dataset"] == dataset_id, "cell"].astype(str))
        )
        selected_cell = (
            reference_cell
            if reference_cell in available_cells or not available_cells
            else closest_cell(available_cells)
        )
        performance_rows: list[dict[str, object]] = []
        if is_classification:
            source_rows = [
                row
                for row in classification
                if row["dataset"] == dataset_id and row["cell"] == selected_cell
            ]
            for source_row in source_rows:
                model_id = str(source_row["model"])
                values = {key: source_row[f"{key}__mean"] for key, _label, _better in metric_specs}
                performance_rows.append(
                    {
                        **models[model_id],
                        "values": values,
                        "folds": max(
                            int(source_row[f"{key}__count"] or 0)
                            for key, _label, _better in metric_specs
                        ),
                    }
                )
        else:
            source_rows = regression[
                (regression["dataset"] == dataset_id) & (regression["cell"] == selected_cell)
            ]
            for model_id, frame in source_rows.groupby("model", sort=False):
                values = {key: float(frame[key].mean()) for key, _label, _better in metric_specs}
                performance_rows.append(
                    {
                        **models[str(model_id)],
                        "values": values,
                        "folds": int(frame[metric_specs[0][0]].count()),
                    }
                )

        ranking_key, _ranking_label, ranking_direction = metric_specs[0]
        performance_rows.sort(
            key=lambda row: (
                row["values"][ranking_key] is None,
                (
                    -float(row["values"][ranking_key])
                    if ranking_direction == "high" and row["values"][ranking_key] is not None
                    else (
                        float(row["values"][ranking_key])
                        if row["values"][ranking_key] is not None
                        else math.inf
                    )
                ),
            )
        )
        dataset["performance"] = {
            "cell": selected_cell,
            "cell_label": (
                reference_label if selected_cell == reference_cell else cell_label(selected_cell)
            ),
            "is_reference_cell": selected_cell == reference_cell,
            "metrics": [
                {"key": key, "label": label, "better": better}
                for key, label, better in metric_specs
            ],
            "models": performance_rows,
        }


def write_dataset_explorer(
    site_dir: Path, dashboard: dict, classification: list[dict], regression: pd.DataFrame
) -> None:
    """Export a compact registry and per-dataset scores for every nominal grid cell."""
    regression_means = (
        regression.groupby(["dataset", "cell", "model"])[["rmse", "mae", "r2"]].mean().reset_index()
    )
    output_dir = site_dir / "data" / "datasets"
    registry = []
    for dataset in dashboard["datasets"]:
        dataset_id = dataset["dataset_id"]
        metrics = dataset["performance"]["metrics"]
        rows = []
        if dataset["task"] == "Classification":
            for row in classification:
                if row["dataset"] != dataset_id:
                    continue
                rows.append(
                    {
                        "cell": row["cell"],
                        "model_id": row["model"],
                        "values": {
                            metric["key"]: row[f"{metric['key']}__mean"] for metric in metrics
                        },
                    }
                )
        else:
            for row in regression_means.loc[regression_means["dataset"] == dataset_id].to_dict(
                "records"
            ):
                rows.append(
                    {
                        "cell": row["cell"],
                        "model_id": row["model"],
                        "values": {metric["key"]: row[metric["key"]] for metric in metrics},
                    }
                )
        for row in rows:
            assert row["model_id"] in dashboard["models"], row
            row["values"] = {
                key: round(float(value), 8) if pd.notna(value) else None
                for key, value in row["values"].items()
            }
        assert len({(row["cell"], row["model_id"]) for row in rows}) == len(rows), dataset_id
        filename = hashlib.sha256(dataset_id.encode("utf-8")).hexdigest()[:16] + ".json"
        metadata = {key: value for key, value in dataset.items() if key != "performance"}
        registry.append(
            {
                **metadata,
                "metrics": metrics,
                "default_cell": dataset["performance"]["cell"],
                "scores_file": filename,
            }
        )
        write_json(output_dir / filename, {"dataset_id": dataset_id, "scores": rows})
    write_json(
        output_dir / "index.json",
        {
            "meta": dashboard["meta"],
            "models": dashboard["models"],
            "cell_options": dashboard["cell_options"],
            "datasets": registry,
        },
    )
    active = {dataset["scores_file"] for dataset in registry}
    for previous in output_dir.glob("*.json"):
        if re.fullmatch(r"[0-9a-f]{16}\.json", previous.name) and previous.name not in active:
            previous.unlink()


def _domain_elo_task(
    task: tuple[
        str,
        str,
        str,
        str,
        pd.DataFrame,
        int,
    ],
) -> list[dict[str, object]]:
    cell, cell_label_value, metric, domain, table, n_boot = task
    rows = []
    ranking = compute_elo(
        table,
        n_boot=n_boot,
        random_state=0,
    )
    for ranking_row in ranking.to_dict(orient="records"):
        rows.append(
            {
                "cell": cell,
                "cell_label": cell_label_value,
                "domain": domain,
                "metric": metric,
                "model_id": str(ranking_row["model_id"]),
                "Elo": int(ranking_row["Elo"]),
                "Elo_lo": int(ranking_row["Elo_lo"]),
                "Elo_hi": int(ranking_row["Elo_hi"]),
                "n_targets": int(ranking_row["n_targets"]),
            }
        )
    return rows


def domain_elo_algorithm_sha256() -> str:
    digest = hashlib.sha256(inspect.getsource(_domain_elo_task).encode("utf-8"))
    digest.update(json.dumps(DOMAIN_ELO_OUTPUT_FIELDS).encode("ascii"))
    for path in DOMAIN_ELO_IMPLEMENTATION_FILES:
        digest.update(read_lf_bytes(path))
    for dependency in DOMAIN_ELO_DEPENDENCIES:
        digest.update(f"{dependency}=={version(dependency)}\n".encode("ascii"))
    return digest.hexdigest()


def fold_scores_sha256(scores: pd.DataFrame) -> str:
    ordered = scores.sort_values(["model", "key", "seed"])
    payload = [
        [str(row.model), str(row.key), int(row.seed), float(row.score).hex()]
        for row in ordered.itertuples(index=False)
    ]
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def domain_elo_task_input_sha256(
    cell: str,
    cell_label_value: str,
    metric: str,
    domain: str,
    bootstrap_rounds: int,
    table: pd.DataFrame,
) -> str:
    payload = {
        "cell": cell,
        "cell_label": cell_label_value,
        "metric": metric,
        "domain": domain,
        "bootstrap_rounds": bootstrap_rounds,
        "fold_scores_sha256": fold_scores_sha256(table),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def domain_elo_output_sha256(rows: list[dict[str, object]]) -> str:
    payload = [
        {field: row[field] for field in DOMAIN_ELO_OUTPUT_FIELDS}
        for row in sorted(
            rows,
            key=lambda row: tuple(str(row[field]) for field in DOMAIN_ELO_OUTPUT_FIELDS),
        )
    ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_domain_elo(
    elo: list[dict[str, object]],
    models: dict[str, dict[str, str]],
    datasets: list[dict[str, object]],
    complete_cells: list[str],
    bootstrap_rounds: int,
    workers: int = 1,
    reuse_dashboards: tuple[dict[str, object], ...] = (),
    *,
    clf: pd.DataFrame,
    reg: pd.DataFrame,
) -> tuple[list[str], list[str], list[dict[str, object]], dict[str, object]]:
    assert workers > 0
    domain_of = modality_memberships(datasets)
    metric_datasets = set(clf["dataset"].astype(str)) | set(reg["dataset"].astype(str))
    missing = sorted(metric_datasets - set(domain_of))
    assert not missing, f"Metric datasets have no registered modality: {missing}"
    domains = sorted({domain for dataset in metric_datasets for domain in domain_of[dataset]})

    metrics = list(ELO_METRICS) if not clf.empty else ["f1_macro"]
    rows = []
    cell_labels = {cell: cell_label(cell) for cell in complete_cells}
    task_tables: dict[tuple[str, str, str], pd.DataFrame] = {}
    for cell in complete_cells:
        clf_cell = clf[clf["cell"] == cell]
        reg_cell = reg[reg["cell"] == cell]
        for metric in metrics:
            for domain in ["all", *domains]:
                domain_datasets = (
                    metric_datasets
                    if domain == "all"
                    else {dataset for dataset in metric_datasets if domain in domain_of[dataset]}
                )
                table = fold_scores(
                    clf_cell[clf_cell["dataset"].isin(domain_datasets)],
                    reg_cell[reg_cell["dataset"].isin(domain_datasets)],
                    clf_metric=metric,
                )
                task_tables[(cell, metric, domain)] = table

    algorithm_sha256 = domain_elo_algorithm_sha256()
    input_sha256 = {
        task: domain_elo_task_input_sha256(
            cell,
            cell_labels[cell],
            metric,
            domain,
            bootstrap_rounds,
            table,
        )
        for task, table in task_tables.items()
        for cell, metric, domain in [task]
    }
    source_indexes = []
    for source in reuse_dashboards:
        if "domain_elo_cache" not in source or "domain_elo" not in source:
            continue
        cached = source["domain_elo_cache"]
        if cached["algorithm_sha256"] != algorithm_sha256:
            continue
        rows_by_task: dict[tuple[str, str, str], list[dict[str, object]]] = {}
        for row in source["domain_elo"]:
            task = (str(row["cell"]), str(row["metric"]), str(row["domain"]))
            if task in task_tables:
                rows_by_task.setdefault(task, []).append(row)
        if "tasks" in cached:
            source_indexes.append((cached["tasks"], rows_by_task))

    reused_tasks: set[tuple[str, str, str]] = set()
    reused_rows: list[dict[str, object]] = []
    for task in task_tables:
        cache_key = json.dumps(task, separators=(",", ":"))
        for cached_tasks, rows_by_task in source_indexes:
            task_rows = rows_by_task[task] if task in rows_by_task else []
            if cache_key not in cached_tasks:
                continue
            cached_task = cached_tasks[cache_key]
            if cached_task["input_sha256"] != input_sha256[task]:
                continue
            if cached_task["output_sha256"] != domain_elo_output_sha256(task_rows):
                continue
            reused_tasks.add(task)
            reused_rows.extend(dict(row) for row in task_rows)
            break
    for row in reused_rows:
        row.update(models[str(row["model_id"])])
    rows.extend(reused_rows)

    refresh_tasks = set(task_tables) - reused_tasks
    print(
        f"Domain Elo cache: reused {len(reused_tasks)}/{len(task_tables)} tasks; "
        f"recomputing {len(refresh_tasks)} tasks."
    )
    tasks = [
        (
            cell,
            cell_labels[cell],
            metric,
            domain,
            table,
            bootstrap_rounds,
        )
        for (cell, metric, domain), table in task_tables.items()
        if (cell, metric, domain) in refresh_tasks
    ]
    if workers == 1 or len(tasks) <= 1:
        results = map(_domain_elo_task, tasks)
        for cell_rows in tqdm(results, total=len(tasks), desc="Elo", unit="pool", mininterval=1):
            for row in cell_rows:
                row.update(models[str(row["model_id"])])
                rows.append(row)
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            initializer=threadpool_limits,
            initargs=(1,),
        ) as pool:
            futures = [pool.submit(_domain_elo_task, task) for task in tasks]
            for future in tqdm(
                concurrent.futures.as_completed(futures),
                total=len(tasks),
                desc="Elo",
                unit="pool",
                mininterval=1,
            ):
                cell_rows = future.result()
                for row in cell_rows:
                    row.update(models[str(row["model_id"])])
                    rows.append(row)
    metric_order = {metric: index for index, metric in enumerate(metrics)}
    domain_order = {domain: index for index, domain in enumerate(["all", *domains])}
    rows.sort(
        key=lambda row: (
            cell_sort_key(str(row["cell"])),
            metric_order[str(row["metric"])],
            domain_order[str(row["domain"])],
            -int(row["Elo"]),
            str(row["model_id"]),
        )
    )
    available = {str(row["domain"]) for row in rows}
    domains = [domain for domain in domains if domain in available]
    cache = {
        "algorithm_sha256": algorithm_sha256,
        "tasks": {
            json.dumps(task, separators=(",", ":")): {
                "input_sha256": input_sha256[task],
                "output_sha256": domain_elo_output_sha256(
                    [row for row in rows if (row["cell"], row["metric"], row["domain"]) == task]
                ),
            }
            for task in task_tables
        },
    }
    return ["all", *domains], metrics, rows, cache


def build_model_card_coverage(
    datasets: list[dict[str, object]],
    complete_cells: list[str],
    scores: pd.DataFrame,
) -> list[dict[str, object]]:
    domain_of = modality_memberships(datasets)
    scores = scores[scores["cell"].isin(complete_cells)].copy()
    scores["domain"] = scores["dataset"].astype(str).map(domain_of)
    assert scores["domain"].notna().all(), "Model-card datasets lack modality metadata"
    scores = scores.explode("domain")
    assert scores["imputed"].dtype == bool, scores["imputed"].dtype

    rows = []
    for (cell, model, domain), frame in scores.groupby(["cell", "model", "domain"], sort=False):
        failed = int(frame["imputed"].sum())
        rows.append(
            {
                "cell": str(cell),
                "model_id": str(model),
                "domain": str(domain),
                "successful_fits": int(len(frame) - failed),
                "failed_fits": failed,
            }
        )
    rows.sort(
        key=lambda row: (
            cell_sort_key(str(row["cell"])),
            str(row["domain"]),
            str(row["model_id"]),
        )
    )
    return rows


def build_cost_grid(
    models: dict[str, dict[str, str]],
    datasets: list[dict[str, object]],
    complete_cells: list[str],
    domains: list[str],
    metrics: list[str],
    scores: pd.DataFrame,
    run_stats: pd.DataFrame,
    adaptive: bool = False,
) -> list[dict[str, object]]:
    domain_of = modality_memberships(datasets)
    if scores.empty:
        return []
    scores = scores[scores["cell"].isin(complete_cells)].copy()
    scores["domain"] = scores["dataset"].astype(str).map(domain_of)
    assert scores["domain"].notna().all(), "Cost-grid datasets lack modality metadata"
    scores["timing_cell"] = scores["cell"]
    if adaptive:
        fallback = scores["fallback"].fillna(False).astype(bool)
        scores.loc[fallback, "timing_cell"] = scores.loc[fallback, "reused_from_cell"]
        assert scores.loc[fallback, "timing_cell"].astype(bool).all(), (
            "Adaptive fallback rows must identify their timing source cell"
        )

    run_stats = run_stats[run_stats["status"] == "pass"][
        ["cell", "seed", "key", "model", "train_time_s", "inference_time_s"]
    ].rename(columns={"cell": "timing_cell"})
    timing_columns = ["train_time_s", "inference_time_s"]
    run_stats = run_stats.dropna(subset=timing_columns)
    run_stats["total_time_s"] = run_stats["train_time_s"] + run_stats["inference_time_s"]
    assert not run_stats.duplicated(["timing_cell", "seed", "key", "model"]).any()
    merged = scores.merge(run_stats, on=["timing_cell", "seed", "key", "model"], how="inner")

    rows: list[dict[str, object]] = []
    for cell in complete_cells:
        cell_rows = merged[merged["cell"] == cell]
        for domain in domains:
            selected = cell_rows
            if domain != "all":
                selected = cell_rows.loc[cell_rows["domain"].map(lambda tags: domain in tags)]
            if selected.empty:
                continue
            aggregated = selected.groupby("model", sort=True).agg(
                train_time_s=("train_time_s", "median"),
                inference_time_s=("inference_time_s", "median"),
                total_time_s=("total_time_s", "median"),
                **{metric: (metric, "mean") for metric in metrics},
            )
            for model_id, values in aggregated.iterrows():
                model_id = str(model_id)
                row: dict[str, object] = {
                    "cell": cell,
                    "domain": domain,
                    "model_id": model_id,
                    "train_time_s": float(values["train_time_s"]),
                    "inference_time_s": float(values["inference_time_s"]),
                    "total_time_s": float(values["total_time_s"]),
                }
                row.update({metric: float(values[metric]) for metric in metrics})
                row.update(models[model_id])
                rows.append(row)
    return rows


def parse_cell(cell: str) -> tuple[int | None, int | None]:
    match = CELL_RE.fullmatch(cell)
    assert match, f"Invalid cell identifier: {cell}"
    cap_token, sample_token = match.groups()
    cap = None if cap_token == "full" else int(cap_token)
    samples = None if sample_token is None else int(sample_token)
    return cap, samples


def cell_sort_key(cell: str) -> tuple[float, float]:
    cap, samples = parse_cell(cell)
    return (math.inf if cap is None else cap, math.inf if samples is None else samples)


def write_leaderboard_export(dashboard: dict[str, object], output: Path) -> dict[str, object]:
    payload = {
        "schema_version": 1,
        "snapshot_utc": dashboard["meta"]["snapshot_utc"],
        "reference_cell": dashboard["meta"]["reference_cell"],
        "primary_analysis_view": "strict",
        "models": dashboard["models"],
        "cell_options": dashboard["cell_options"],
        "reference": dashboard["reference"],
        "cell_elo": dashboard["cell_elo"],
        "analysis_views": {
            name: {
                "reference": view["reference"],
                "cell_elo": view["cell_elo"],
            }
            for name, view in dashboard["analysis_views"].items()
        },
    }
    write_json(output, payload)
    return {
        "name": "Leaderboard JSON",
        "path": "data/leaderboard.json",
        "records": len(payload["cell_elo"]),
        "bytes": output.stat().st_size,
        "sha256": sha256_file(output),
        "source": "generated from data/dashboard.json",
        "format": "json",
        "available": True,
    }


def cell_label(cell: str) -> str:
    cap, samples = parse_cell(cell)
    return f"p={'all' if cap is None else f'{cap:,}'}, n={'all' if samples is None else f'{samples:,}'}"


def classification_summary(frame):
    metrics = list(ELO_METRICS)
    summary = (
        frame.groupby(["cell", "dataset", "model"], dropna=False)[metrics]
        .agg(["mean", "count"])
        .reset_index()
    )
    summary.columns = ["__".join(column).rstrip("_") for column in summary.columns]
    return clean_json(summary.to_dict("records"))


def build_view(
    frames, models, datasets, cells, reference_cell, run_stats, n_boot, workers, reuse, adaptive
):
    clf, reg = frames["classification"], frames["regression"]
    scored = [frame for frame in (clf, reg) if not frame.empty]
    pooled = pd.concat(scored, ignore_index=True) if scored else clf
    domains, metrics, domain_elo, cache = build_domain_elo(
        [],
        models,
        datasets,
        cells,
        n_boot,
        workers,
        reuse,
        clf=clf,
        reg=reg,
    )
    elo = [
        dict(row) for row in domain_elo if row["domain"] == "all" and row["metric"] == "f1_macro"
    ]
    reference = [dict(row) for row in elo if row["cell"] == reference_cell]
    for metric, frame in (("f1_macro", clf), ("rmse", reg)):
        means = frame[frame["cell"] == reference_cell].groupby("model")[metric].mean()
        for row in reference:
            row[metric] = float(means[row["model_id"]]) if row["model_id"] in means else None
    if elo:
        table = (
            pd.DataFrame(elo)
            .pivot(index="model_id", columns="cell", values="Elo")
            .reindex(columns=cells)
        )
        correlations = clean_json(table.corr(method="spearman").to_numpy().tolist())
    else:
        correlations = [[None for _ in cells] for _ in cells]
    return {
        "cell_options": [
            {
                "id": cell,
                "label": cell_label(cell),
                "feature_cap": parse_cell(cell)[0],
                "n_train": parse_cell(cell)[1],
            }
            for cell in cells
        ],
        "cell_elo": elo,
        "reference": reference,
        "domains": domains,
        "elo_metrics": metrics,
        "domain_elo": domain_elo,
        "domain_elo_cache": cache,
        "model_card_coverage": build_model_card_coverage(datasets, cells, pooled),
        "cost_grid": build_cost_grid(
            models, datasets, cells, domains, metrics, clf, run_stats, adaptive
        ),
        "regression_cost_grid": build_cost_grid(
            models, datasets, cells, domains, ["r2", "rmse"], reg, run_stats, adaptive
        ),
        "pooled_cost_grid": build_cost_grid(
            models,
            datasets,
            cells,
            domains,
            [],
            pooled,
            run_stats,
            adaptive,
        ),
        "rank_correlations": {"cells": cells, "matrix": correlations},
    }


def write_citation_version(output: Path, package_version: str) -> None:
    """Stamp the package version into the published citation files.

    Builds from a source checkout also update the repository's root CITATION.cff.
    """
    cff = (r"^version: [^\r\n]*", f"version: {package_version}")
    targets = [
        (output / "CITATION.cff", cff),
        (
            output / "CITATION.bib",
            (
                r"^  note          = \{TabBench-Bio version [^}\r\n]*\}",
                f"  note          = {{TabBench-Bio version {package_version}}}",
            ),
        ),
    ]
    repository = PACKAGE_ROOT.parents[1]
    if (repository / "pyproject.toml").is_file():
        targets.append((repository / "CITATION.cff", cff))
    for path, (pattern, line) in targets:
        text, count = re.subn(pattern, line, path.read_bytes().decode("utf-8"), flags=re.M)
        assert count == 1, f"Expected one version line in {path}"
        path.write_bytes(text.encode("utf-8"))


def build_website(
    database: Path,
    output: Path,
    *,
    cells=None,
    workers=1,
    n_boot=DEFAULT_N_BOOT,
    reference_cell=None,
    external_database: Path | None = None,
    external_inputs: list[Path] | None = None,
):
    """Write the deployable static website and return its dashboard and strict metrics."""
    assert workers > 0 and n_boot > 0
    database, output = database.resolve(), output.resolve()
    metric_cache = output.with_name(output.name + ".cache") / "fold_metrics.sqlite"
    print(f"Fold-metric cache: {metric_cache}", flush=True)
    configs, frames, status, attempt_count = read_inputs(
        database, cells, workers=workers, metric_cache=metric_cache
    )
    ordered_cells = sorted(configs, key=cell_sort_key)
    if reference_cell is None:
        reference_cell = "cap_10000_n100" if "cap_10000_n100" in configs else ordered_cells[0]
    assert reference_cell in configs, f"Reference cell absent: {reference_cell}"
    inputs = [external_database] if external_database is not None else []
    inputs.extend(external_inputs or [])
    external = load_external_evaluations(database, inputs, reference_cell) if inputs else []
    model_ids = sorted(
        {model for config in configs.values() for model in config["models"]} | set(status["model"])
    )
    registry = load_model_registry(configs.values())
    models = {key: model_meta(key, registry) for key in model_ids}
    datasets = dataset_metadata(configs)
    for dataset in datasets:
        add_dataset_sources(dataset)
    progress = progress_summary(configs, status)
    dashboard_path = output / "data" / "dashboard.json"
    prior = ()
    if dashboard_path.is_file():
        previous = json.loads(dashboard_path.read_text(encoding="utf-8"))
        if "analysis_views" in previous:
            prior = tuple(unpack_tables(view) for view in previous["analysis_views"].values())
            if "analysis_view_files" in previous:
                prior += tuple(
                    unpack_tables(json.loads((output / relative).read_text(encoding="utf-8")))
                    for relative in previous["analysis_view_files"].values()
                )
    views = {}
    for name, metrics in frames.items():
        print(f"Building {name} dashboard ({len(ordered_cells)} cells)", flush=True)
        views[name] = build_view(
            metrics,
            models,
            datasets,
            ordered_cells,
            reference_cell,
            status,
            n_boot,
            workers,
            (*views.values(), *prior),
            name == "adaptive",
        )
    summary = classification_summary(frames["strict"]["classification"])
    add_dataset_performance(
        datasets,
        models,
        reference_cell,
        cell_label(reference_cell),
        summary,
        frames["strict"]["regression"],
    )
    dashboard = {
        "schema_version": DASHBOARD_SCHEMA_VERSION,
        "meta": {
            "title": "TabBench Bio",
            "tagline": "A living benchmark for tabular learning in biomedical HDLSS regimes.",
            "snapshot_utc": progress["snapshot_utc"],
            "reference_cell": reference_cell,
            "paper_url": "https://openreview.net/forum?id=DsF9dWgvpF",
            "github_url": "https://github.com/not-a-feature/TabBench-Bio",
            "domain": "tabbench-bio.eu",
            "contact_url": "https://github.com/not-a-feature/TabBench-Bio/issues",
            "affiliation": "Methods in Medical Informatics, University of Tübingen",
            "plot_excluded_models": hidden_model_ids(registry),
            "primary_analysis_view": "strict_nominal_cell",
            "adaptive_analysis_role": "sensitivity_only",
            "paper_analysis_view": "strict",
            "configured_model_count": len(set(model_ids) - {"DUMMY", "AUTOGLUON"}),
            "evaluation_points_per_model": sum(
                len(get_seeds(config))
                * (len(config["datasets_classification"]) + len(config["datasets_regression"]))
                for config in configs.values()
            ),
            "bootstrap_rounds": n_boot,
        },
        "progress": progress,
        "failure_summary": (
            status.assign(
                clinical=status["dataset"].isin(
                    [
                        name
                        for name, tags in modality_memberships(datasets).items()
                        if "Clinical" in tags
                    ]
                ),
                modality=status["dataset"].map(
                    {row["dataset_id"]: row["modality"] for row in datasets}
                ),
            )
            .groupby(["model", "cell", "modality", "clinical", "status"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=["pass", "fail", "skip"], fill_value=0)
            .rename_axis(["model_id", "cell", "modality", "clinical"])
            .reset_index()
            .to_dict("records")
        ),
        "models": models,
        "datasets": datasets,
        **views["strict"],
        "analysis_views": views,
        "raw_exports": [
            {
                "name": "Results SQLite",
                "path": LATEST_RESULTS_URL,
                "records": attempt_count,
                "bytes": database.stat().st_size,
                "sha256": sha256_file(database),
                "metadata_scope": "website_snapshot",
                "source": database.name,
                "format": "sqlite3",
                "available": True,
                "upload_filename": database.name,
            }
        ],
    }
    # Template files contain no generated results or local paths.
    shutil.copytree(PACKAGE_ROOT / "web", output, dirs_exist_ok=True)
    write_citation_version(output, version("tabbench-bio"))
    ignore_path = output / ".gitignore"
    ignore_rules = ignore_path.read_text(encoding="utf-8") if ignore_path.exists() else ""
    if "/local/" not in ignore_rules.splitlines():
        ignore_path.write_text(ignore_rules.rstrip("\n") + "\n/local/\n", encoding="utf-8")
    entry = write_leaderboard_export(dashboard, output / "data" / "leaderboard.json")
    dashboard["raw_exports"].insert(0, entry)
    write_dashboard_payload(dashboard_path, dashboard)
    write_artifacts(output, dashboard)
    write_dataset_explorer(output, dashboard, summary, frames["strict"]["regression"])
    write_home_summary(output, dashboard)
    if external:
        write_external_comparison(
            output,
            external,
            frames["strict"]["classification"],
            dashboard,
            n_boot,
            database,
        )
    else:
        clear_external_comparison(output, database)
    write_agent_metadata(output, dashboard)
    write_social_preview(output)
    print(f"Website: {output / 'index.html'}", flush=True)
    return dashboard, frames["strict"]
