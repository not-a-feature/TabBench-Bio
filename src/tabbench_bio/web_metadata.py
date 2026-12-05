"""Generate the complete public agent guide and search metadata from current results."""

import json
import re
from collections import Counter
from html import escape as escape_html
from pathlib import Path
from xml.sax.saxutils import escape

from tabbench_bio.io_utils import read_lf_bytes
from tabbench_bio.releases import LATEST_RESULTS_URL
from tabbench_bio.resources import resource_root
from tabbench_bio.static_pages import detail_url, model_label, write_static_pages

SKILL_NAME = "biomedical-tabular-model-selection"


def write_artifacts(site_dir: Path, dashboard: dict) -> None:
    cards = []
    releases_url = dashboard["meta"]["github_url"].rstrip("/") + "/releases"
    for file in dashboard["raw_exports"]:
        name = escape_html(file["name"])
        path = file["path"] or ""
        amount = file["bytes"]
        unit = "B"
        for larger_unit in ("KB", "MB", "GB"):
            if amount < 1000:
                break
            amount /= 1000
            unit = larger_unit
        size = f"{amount:.0f}" if unit == "B" else f"{amount:.1f}"
        detail = f"{file['records']:,} records · {size} {unit}"
        release = path.rstrip("/") == releases_url
        download = "" if release else " download"
        arrow = "↗" if release else "↓"
        if file["format"] == "sqlite3":
            path = LATEST_RESULTS_URL
            detail = "Download from the latest GitHub release"
            download = ""
        elif file.get("available") is False and not release:
            cards.append(
                f'<div class="data-file data-file-pending"><span><strong>{name}</strong>'
                f'<span>{detail} · release upload pending</span></span> <b aria-hidden="true">…</b></div>'
            )
            continue
        cards.append(
            f'<a class="data-file" href="{escape_html(path)}"{download}><span><strong>{name}</strong>'
            f'<span>{detail}</span></span> <b aria-hidden="true">{arrow}</b></a>'
        )
    path = site_dir / "artifacts.html"
    html = path.read_text(encoding="utf-8")
    opening = '<div id="raw-files" class="data-grid" aria-live="polite">'
    cards_html = "\n          ".join(cards)
    path.write_text(
        html.replace(f"{opening}</div>", f"{opening}\n          {cards_html}\n        </div>"),
        encoding="utf-8",
    )


def build_llms_text(dashboard: dict[str, object], project_url: str) -> str:
    project_url = project_url.rstrip("/")
    meta = dashboard["meta"]
    datasets = dashboard["datasets"]
    task_counts = Counter(str(row["task"]).lower() for row in datasets)
    modality_counts = Counter(str(row["modality"]) for row in datasets)
    modality_summary = ", ".join(
        f"{modality}: {count}" for modality, count in sorted(modality_counts.items())
    )
    reference = sorted(dashboard["reference"], key=lambda row: row["Elo"], reverse=True)
    reference_label = next(
        cell["label"] for cell in dashboard["cell_options"] if cell["id"] == meta["reference_cell"]
    )
    leaders = (
        "\n".join(
            f"{rank}. {row['display']}: Elo {int(row['Elo']):,} "
            f"(95% CI {int(row['Elo_lo']):,}–{int(row['Elo_hi']):,}; "
            f"{int(row['n_targets']):,} targets)"
            for rank, row in enumerate(reference[:5], start=1)
        )
        or "No comparable completed folds with Random Forest yet."
    )
    rated_cell_count = len({row["cell"] for row in dashboard["cell_elo"]})
    intervals_overlap = len(reference) >= 2 and any(
        row["Elo_hi"] >= reference[0]["Elo_lo"] for row in reference[1:5]
    )
    uncertainty_note = (
        "The leading intervals overlap, so the displayed order should not be interpreted as a "
        "statistically resolved universal ranking. Use the interactive controls or canonical "
        "database for other operating points."
        if intervals_overlap
        else "Use the interactive controls or canonical database for other operating points and "
        "per-dataset comparisons."
    )
    evaluated_models = ", ".join(
        sorted(str(row["display"]) for row in dashboard["models"].values())
    )
    flagged_models = sorted(
        str(model["display"])
        for model in dashboard["models"].values()
        if model["training_data_overlap"]
    )
    overlap_note = ""
    if flagged_models:
        disclaimers = "\n".join(
            f"- † {name}: Part of the benchmark training data was used in the training process of this model."
            for name in flagged_models
        )
        overlap_note = (
            "## Training-data overlap\n\n"
            + disclaimers
            + "\n\nThese models remain in the benchmark results but are excluded from the Reference leaders podium and social card.\n\n"
        )
    paper_url = str(meta["paper_url"])
    if not paper_url.startswith(("https://", "http://")):
        paper_url = f"{project_url}/{paper_url.lstrip('/')}"
    sqlite_export = next(row for row in dashboard["raw_exports"] if row["format"] == "sqlite3")
    sqlite_url = sqlite_export["path"] or "https://github.com/not-a-feature/TabBench-Bio/releases/"
    sqlite_line = (
        f"- [Latest released results SQLite]({sqlite_url}). "
        f"The website snapshot used {int(sqlite_export['records']):,} attempts "
        f"and a database with SHA-256 `{sqlite_export['sha256']}`; "
        "the latest release may differ. Check the GitHub release asset digest before downloading."
    )
    return f"""# TabBench-Bio

> TabBench-Bio is a living benchmark for tabular learning in high-dimensional biomedical regimes. It compares classical models, neural networks, AutoML, and tabular foundation models across controlled feature and sample budgets.

Use the pages below for context and the canonical SQLite database for exact, structured results. Rankings are operating-point dependent and descriptive rather than universal. The website opens in Strict (primary) mode by default, matching the paper's primary analysis and using nominal-cell results without substitution. Dashboard JSON includes analysis_views.strict (primary). Its analysis_view_files map links separate Adaptive and Failures-omitted JSON files, loaded on demand. Leaderboard JSON top-level rankings follow the Strict default. Adaptive sensitivity results may reuse a verified smaller training-sample cell after a memory failure and are not measurements at the requested larger sample size. All explicit analysis_views remain available. All failed fits, including tuned models, use the constant predictor at the same cell, dataset and fold. A failure without its required source result stays missing. The Failures-omitted view drops failed runs instead of imputing them, which removes a model from those targets, so its ranking is computed on differing target pools and reads as an optimistic bound. Dataset-specific score exports use Strict results.

## Results

- Generated from the result bundle at {meta["snapshot_utc"]}.
- {len(datasets):,} registered datasets: {task_counts["classification"]:,} classification, {task_counts["regression"]:,} regression.
- Dataset modalities: {modality_summary}.
- {int(meta["configured_model_count"]):,} configured model configurations; {len(dashboard["models"]):,} currently represented in aggregate results.
- {rated_cell_count:,} of {len(dashboard["cell_options"]):,} feature-by-sample operating points currently have Strict Elo ratings.
- {int(meta["evaluation_points_per_model"]):,} configured dataset-cell-fold evaluation points per model.

## Current reference results

The predeclared reference operating point is {reference_label}. Bradley–Terry Elo combines the classification and regression target comparisons at this cell and anchors Random Forest at 1,000. Target-bootstrap intervals quantify ranking uncertainty.

{leaders}

{uncertainty_note}

## Evaluated models

{evaluated_models}.

{overlap_note}## Tuned models and chart interpretation

Tuned models use a small predefined grid under a one-hour budget. Candidates are selected on a training-only holdout, then the winner is refitted on the full training fold. The frozen result configuration records the grid and selection protocol.

Read `models[model_id].tuned_from` and `training_data_overlap` from the dashboard model metadata; these come from the JSON model registry. Untuned Random Forest remains the Elo reference at 1,000. Paired bars show untuned Elo plus the signed tuning change, with a diamond at tuned Elo. Paired rows are ordered by max(untuned Elo, tuned Elo); this display ordering leaves the original ratings unchanged. Only the tuned 95% interval is drawn for a pair; it is not an interval on the tuning change. Displayed error bars are clipped at zero; original statistical intervals remain available in exports and hover details. Budget-response line plots omit untuned parents when their tuned versions are shown, while exports retain both. Unpaired models remain visible.

System configuration: NVIDIA L40S with 48 GB VRAM, 16 CPU cores and 80 GB RAM.

## Agent skill

Here is a skill for your agent: [TabBench-Bio model selection]({project_url}/skill.md).
Use it to match task, modality, budgets and compute constraints, and interpret uncertainty and training-data overlap.
Download the Markdown file directly; no repository clone is needed.

## Primary pages

- [Benchmark and interactive results]({project_url}/)
- [Dataset registry]({project_url}/datasets/)
- [Model registry]({project_url}/models/)
- [Artifact browser]({project_url}/artifacts.html)
- [Manuscript]({paper_url})

## Machine-readable data

- [Dashboard JSON]({project_url}/data/dashboard.json): modality-specific rankings, costs, coverage, analysis views and model flags. In schema 12, the largest tables use `columns` and `rows` arrays; pair each column name with the value at the same index in a row. Display measurements use six significant digits; model metadata (including tuning grids) is stored once in models, keyed by model_id. Elo ratings, counts and protocol parameters remain exact.
- [Leaderboard JSON]({project_url}/data/leaderboard.json): aggregate rankings.
- [Dataset index JSON]({project_url}/data/datasets/index.json): task-specific metrics and links to per-dataset scores.

{sqlite_line}

## Citation

If you read or use the benchmark, website, or published result artifacts, cite:

Kreuer, J.; Ouaari, S.; Hellmig, J.; Braitinger, J.; Pfeifer, N. (2026). TabBench-Bio: A Living Benchmark for Machine Learning on High-Dimensional Biomedical Tables. arXiv:2609.07441. https://doi.org/10.48550/arXiv.2609.07441

- [Citation File Format metadata]({project_url}/CITATION.cff)
- Citation target: [TabBench-Bio paper](https://doi.org/10.48550/arXiv.2609.07441)
- Authors: Jules Kreuer, Sofiane Ouaari, Julia Hellmig, Julius Braitinger, and Nico Pfeifer
- DOI: [10.48550/arXiv.2609.07441](https://doi.org/10.48550/arXiv.2609.07441)
- arXiv: [2609.07441](https://arxiv.org/abs/2609.07441)

## Optional

- [Blog]({project_url}/blog/): benchmark summaries, methodology notes, and model timelines
- [Changelog]({project_url}/changelog.html): notable benchmark and website updates
- [GitHub repository](https://github.com/not-a-feature/TabBench-Bio): canonical source code and issue tracker
"""


def sitemap_urls(site_dir: Path, project_url: str) -> list[str]:
    project_url = project_url.rstrip("/")
    paths = [
        "" if path.name == "index.html" else path.name
        for path in sorted(site_dir.glob("*.html"))
        if path.name not in {"dataset.html", "model.html", "datasets.html", "models.html"}
    ]
    paths += ["llms.txt", "skill.md", "CITATION.cff", "CITATION.bib"]
    blog_dir = site_dir / "blog"
    if blog_dir.is_dir():
        if (blog_dir / "index.html").is_file():
            paths.append("blog/")
        for entry in sorted(blog_dir.iterdir()):
            if entry.is_dir() and (entry / "index.html").is_file():
                paths.append(f"blog/{entry.name}/")
            elif entry.is_file() and entry.suffix == ".html" and entry.name != "index.html":
                paths.append(f"blog/{entry.name}")
    for kind in ("models", "datasets"):
        directory = site_dir / kind
        paths += [kind + "/"]
        paths += [
            f"{kind}/{slug}/"
            for slug in json.loads((directory / ".generated-pages.json").read_text())
        ]
    return [f"{project_url}/{path}" for path in paths]


def build_sitemap(site_dir: Path, project_url: str, last_modified: str) -> str:
    urls = "\n".join(
        f"  <url>\n    <loc>{escape(url)}</loc>\n    <lastmod>{last_modified}</lastmod>\n  </url>"
        for url in sitemap_urls(site_dir, project_url)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<!-- Generated by tabbench-bio leaderboard; do not edit manually. -->\n"
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{urls}\n"
        "</urlset>\n"
    )


def write_sitemaps(site_dir: Path, project_url: str, last_modified: str) -> None:
    project_url = project_url.rstrip("/")
    (site_dir / "robots.txt").write_text(
        f"User-agent: *\nAllow: /\n\nSitemap: {project_url}/sitemap.xml\n"
        f"Sitemap: {project_url}/sitemap.txt\n",
        encoding="utf-8",
    )
    (site_dir / "sitemap.xml").write_text(
        build_sitemap(site_dir, project_url, last_modified), encoding="utf-8"
    )
    (site_dir / "sitemap.txt").write_text(
        "\n".join(sitemap_urls(site_dir, project_url)) + "\n", encoding="utf-8"
    )


def write_home_summary(site_dir: Path, dashboard: dict) -> None:
    """Render the reference leaderboard, podium, and counts before browser scripts run."""
    models = dashboard["models"]
    meta = dashboard["meta"]
    strict = dashboard["analysis_views"]["strict"]
    excluded = set(meta["plot_excluded_models"])
    leaders = sorted(
        (
            row
            for row in strict["reference"]
            if row["model_id"] not in excluded
            and row["model_id"] != "AUTOGLUON"
            and not models[row["model_id"]]["training_data_overlap"]
        ),
        key=lambda row: row["Elo"],
        reverse=True,
    )[:3]
    items = []
    for rank, row in enumerate(leaders, 1):
        model = models[row["model_id"]]
        items.append(
            f'<li class="podium-place podium-place-{rank}">'
            '<span class="podium-contender"><span class="podium-model">'
            f"<strong>{escape(model['display'])}</strong><span>{escape(model['category'])}</span></span>"
            f'<span class="podium-score"><strong>{row["Elo"]:,}</strong>'
            f"<span>CI {row['Elo_lo']:,}–{row['Elo_hi']:,}</span></span></span>"
            f'<span class="podium-step" aria-label="Rank {rank}">{rank}</span></li>'
        )
    note = ""
    if leaders:
        first = leaders[0]
        setting = f"Macro-F1 Elo · {first['cell_label']} · {first['n_targets']:,} targets"
        overlap = any(row["Elo_hi"] >= first["Elo_lo"] for row in leaders[1:])
        suffix = (
            "95% intervals overlap, so the ordering is descriptive."
            if overlap
            else "rankings can change with the data budget."
        )
        note = escape(f"Top-rated at the reference setting ({setting}); {suffix}")

    reference_label = next(
        cell["label"] for cell in strict["cell_options"] if cell["id"] == meta["reference_cell"]
    )
    reference_rows = sorted(
        (row for row in strict["reference"] if row["model_id"] not in excluded),
        key=lambda row: (-row["Elo"], row["model_id"]),
    )
    leaderboard_rows = []
    for row in reference_rows:
        identifier = row["model_id"]
        label = escape_html(model_label(models[identifier]))
        leaderboard_rows.append(
            f'<tr><td><a href="{detail_url("model", identifier)}">{label}</a></td>'
            f"<td>{row['Elo']:,}</td><td>{row['Elo_lo']:,}–{row['Elo_hi']:,}</td>"
            f"<td>{row['n_targets']:,}</td></tr>"
        )
    leaderboard_caption = escape_html(
        f"Strict Macro-F1 Elo across all dataset modalities · {reference_label}"
    )
    replacements = {
        "podium-list": ("ol", "".join(items)),
        "podium-note": ("p", note),
        "elo-reference-caption": ("caption", leaderboard_caption),
        "elo-reference-rows": (
            "tbody",
            "\n".join(leaderboard_rows)
            or '<tr><td colspan="4">No ranking is available for the reference setting yet.</td></tr>',
        ),
        "dataset-count": ("strong", f"{len(dashboard['datasets']):,}"),
        "model-count": ("strong", f"{dashboard['meta']['configured_model_count']:,}"),
        "evaluation-points-per-model": (
            "strong",
            f"{dashboard['meta']['evaluation_points_per_model']:,}",
        ),
    }
    path = site_dir / "index.html"
    html = path.read_text(encoding="utf-8")
    for element_id, (tag, content) in replacements.items():
        pattern = rf'(<{tag}\b[^>]*\bid="{element_id}"[^>]*>).*?(</{tag}>)'
        html, count = re.subn(
            pattern, lambda match: match[1] + content + match[2], html, flags=re.S
        )
        assert count == 1, (element_id, count)
    path.write_text(html, encoding="utf-8")


def write_dataset_registry_summary(site_dir: Path) -> None:
    """Expose the registry and its detail links to clients without JavaScript."""
    registry = json.loads((site_dir / "data/datasets/index.json").read_text(encoding="utf-8"))
    rows = []
    for dataset in sorted(registry["datasets"], key=lambda row: row["display_name"].casefold()):
        detail = detail_url("dataset", dataset["dataset_id"])
        source_url = dataset.get("source_url")
        source = (
            f'<a class="source-link" href="{escape(source_url, {chr(34): "&quot;"})}" '
            f'target="_blank" rel="noreferrer">{escape(dataset["source"])} ↗</a>'
            if source_url
            else escape(dataset["source"])
        )
        cells = [
            f'<a class="dataset-name dataset-link" href="{escape(detail)}">'
            f"{escape(dataset['display_name'])}</a>"
            f'<span class="dataset-id">{escape(dataset["dataset_id"])}</span>',
            escape(dataset["modality"]),
            escape(dataset["target"]),
            escape(dataset["task"]),
            source,
            f'<a class="dataset-open" href="{escape(detail)}">Explore →</a>',
        ]
        rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    path = site_dir / "datasets.html"
    html = path.read_text(encoding="utf-8")
    for element_id, tag, content in (
        ("dataset-table", "tbody", "\n".join(rows)),
        ("dataset-result-count", "span", f"{len(rows)} of {len(rows)} datasets"),
    ):
        html, count = re.subn(
            rf'(<{tag}\b[^>]*\bid="{element_id}"[^>]*>).*?(</{tag}>)',
            lambda match: match[1] + content + match[2],
            html,
            flags=re.S,
        )
        assert count == 1, (element_id, count)
    path.write_text(html, encoding="utf-8")


def write_model_registry_summary(site_dir: Path, dashboard: dict) -> None:
    """Expose the model registry and its detail links without JavaScript."""
    model_rows = []
    for identifier, model in sorted(
        dashboard["models"].items(), key=lambda item: item[1]["display"].casefold()
    ):
        detail = detail_url("model", identifier)
        source_url = model["source_url"]
        source_link = (
            f'<a class="dataset-open" href="{escape(source_url, {chr(34): "&quot;"})}" '
            'target="_blank" rel="noreferrer">Source ↗</a>'
            if source_url
            else "—"
        )
        model_rows.append(
            f'<tr><td><a href="{escape(detail)}">{escape(model_label(model))}</a></td>'
            f"<td>{escape(model['category'])}</td><td>{escape(identifier)}</td>"
            f"<td>{source_link}</td>"
            f'<td><a class="dataset-open" href="{escape(detail)}">Explore →</a></td></tr>'
        )
    path = site_dir / "models.html"
    html = path.read_text(encoding="utf-8")
    html, count = re.subn(
        r'(<tbody id="model-table">).*?(</tbody>)',
        lambda match: match[1] + "\n".join(model_rows) + match[2],
        html,
        flags=re.S,
    )
    assert count == 1
    path.write_text(html, encoding="utf-8")


def write_agent_metadata(site_dir: Path, dashboard: dict) -> None:
    index = site_dir / "index.html"
    html = index.read_text(encoding="utf-8")
    sqlite_export = next(row for row in dashboard["raw_exports"] if row["format"] == "sqlite3")
    sqlite_url = sqlite_export["path"] or "https://github.com/not-a-feature/TabBench-Bio/releases/"
    html, count = re.subn(
        r'(<link rel="alternate" type="application/vnd.sqlite3"\s+href=")[^"]*(")',
        lambda match: match[1] + escape(sqlite_url, {chr(34): "&quot;"}) + match[2],
        html,
    )
    assert count == 1, "Expected one SQLite alternate link"
    index.write_text(html, encoding="utf-8")
    write_dataset_registry_summary(site_dir)
    skill = resource_root() / "skills" / SKILL_NAME
    (site_dir / "skill.md").write_bytes(read_lf_bytes(skill.joinpath("SKILL.md")))
    project_url = "https://" + dashboard["meta"]["domain"]
    write_model_registry_summary(site_dir, dashboard)
    write_static_pages(site_dir, dashboard, project_url)
    (site_dir / "llms.txt").write_text(build_llms_text(dashboard, project_url), encoding="utf-8")
    write_sitemaps(site_dir, project_url, dashboard["meta"]["snapshot_utc"][:10])
