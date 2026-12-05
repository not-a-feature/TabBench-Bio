"""MGnify functional-profile loader, fetch-by-study.

``spec.fetch_id`` is an MGnify study accession (e.g. ``"MGYS00005791"``). The loader
downloads the study's aggregated InterPro (IPR) functional-abundance table — the wide
(10k+ feature) matrix — from the MGnify API and orients it samples x features (log1p).

The label is the sample-metadata field named by ``spec.target`` (curated); when
``spec.target`` is unset it auto-picks the first metadata field (skipping date/coordinate
junk) that splits samples into 2..``MAX_CLASSES`` groups of at least ``MIN_CLASS`` samples
each. Classes smaller than ``MIN_CLASS`` are dropped before labelling.

The T2D endpoint uses frozen clinical labels and one assembly per sample.

The IPR table maps to sample metadata through two id systems: table columns are
run/assembly accessions, resolved to sample accessions via the study's analyses.

The default ``requests`` dependency is imported lazily inside the fetch path.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from tabbench_bio.bio.cache import default_bio_cache_dir
from tabbench_bio.bio.clinical_endpoints import clinical_endpoint
from tabbench_bio.bio.loaders.base import BioRawDataset
from tabbench_bio.io_utils import read_lf_bytes

if TYPE_CHECKING:
    from tabbench_bio.bio.datasets import BioDatasetSpec

API = "https://www.ebi.ac.uk/metagenomics/api/v1"
MIN_CLASS = 30  # a target class needs at least this many samples
MAX_CLASSES = 10  # skip near-unique fields (coordinates, ids)
SKIP_SUBSTRINGS = ("date", "latitude", "longitude")
GROUPING_VERSION = "biological-groups-v1"
GROUP_MAP_PATH = Path(__file__).parents[1] / "data" / "mgnify_groups.json"


def grouping_digest() -> str:
    return hashlib.sha256(read_lf_bytes(GROUP_MAP_PATH)).hexdigest()


def biological_groups(
    X: pd.DataFrame, samples: list[str], sample_groups: dict[str, str]
) -> pd.Series:
    """Keep source participants, sample replicates and identical profiles together."""
    assert len(samples) == len(X)
    missing = sorted(set(samples) - sample_groups.keys())
    assert not missing, f"MGnify samples lack curated biological groups: {missing}"
    identities = [sample_groups[sample] for sample in samples]
    assert all(identities)
    parent = {group: group for group in identities}

    def find(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    # Hash the numerical representation consumed by the adapter. Union whole
    # participant groups, including when a duplicate links two participants.
    first = {}
    for group, row in zip(identities, X.to_numpy(dtype=np.float32)):
        digest = hashlib.sha256(row.tobytes()).digest()
        if digest in first:
            left, right = sorted((find(group), find(first[digest])))
            parent[right] = left
        else:
            first[digest] = group
    return pd.Series([find(group) for group in identities], index=X.index, name="group")


class MgnifyLoader:
    """Fetch an MGnify study's IPR functional profile and frame a metadata-field label."""

    def __init__(self, *, cache_dir: str | Path | None = None) -> None:
        if cache_dir is None:
            cache_dir = default_bio_cache_dir() / "mgnify_raw"
        self.cache_dir = Path(cache_dir)

    def _session(self):
        """A retrying requests Session (EBI's API times out under load)."""
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        session = requests.Session()
        session.headers.update({"Accept": "application/json"})
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(total=4, backoff_factor=1, status_forcelist=(500, 502, 503, 504))
            ),
        )
        return session

    def _ipr_table(self, session, accession: str) -> pd.DataFrame:
        """Download (once) the IPR functional-abundance table, oriented samples x features."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.cache_dir / f"{accession}_IPR_abundances.tsv"
        if not cache_path.exists():
            downloads = session.get(f"{API}/studies/{accession}/downloads", timeout=30).json()
            table_url = None
            for d in downloads["data"]:
                if "IPR_abundances" in d["attributes"]["alias"]:
                    table_url = d["links"]["self"]
                    break
            assert table_url is not None, f"{accession}: no IPR_abundances functional table"
            cache_path.write_text(session.get(table_url, timeout=90).text)

        table = pd.read_csv(cache_path, sep="\t")
        table = table.set_index(table.columns[0]).drop(columns="description", errors="ignore")
        return table.transpose()  # rows = run/assembly accessions, cols = IPR features

    def _sample_of(self, session, accession: str) -> dict[str, str]:
        """Map each run/assembly accession (the table's rows) to its sample accession."""
        sample_of: dict[str, str] = {}
        url = f"{API}/studies/{accession}/analyses?page_size=100"
        while url:
            page = session.get(url, timeout=60).json()
            for analysis in page["data"]:
                rel = analysis["relationships"]
                sample = rel["sample"]["data"]
                if sample is None:
                    continue
                for kind in ("run", "assembly"):
                    ref = rel[kind]["data"]
                    if ref is not None:
                        assert ref["id"] not in sample_of or sample_of[ref["id"]] == sample["id"], (
                            f"{accession}: conflicting sample identities for {ref['id']}"
                        )
                        sample_of[ref["id"]] = sample["id"]
            url = page["links"]["next"]
        return sample_of

    def _metadata_of(self, session, accession: str) -> dict[str, dict[str, str]]:
        """Sample accession -> {metadata field name: value} for every sample in the study."""
        meta_of: dict[str, dict[str, str]] = {}
        url = f"{API}/studies/{accession}/samples?page_size=100"
        while url:
            page = session.get(url, timeout=60).json()
            for s in page["data"]:
                attrs = s["attributes"]
                meta_of[attrs["accession"]] = {
                    m["key"]: m["value"] for m in attrs["sample-metadata"]
                }
            url = page["links"]["next"]
        return meta_of

    def _labels_for_field(self, row_ids, sample_of, meta_of, field) -> dict[str, str]:
        """Per-row label from ``field``, skipping rows that don't map to a value."""
        labels: dict[str, str] = {}
        for row_id in row_ids:
            if row_id not in sample_of:
                continue
            sample = sample_of[row_id]
            if sample not in meta_of or field not in meta_of[sample]:
                continue
            value = meta_of[sample][field]
            if value in (None, ""):
                continue
            labels[row_id] = str(value).strip().lower()
        return labels

    def _pick_field(self, row_ids, sample_of, meta_of, all_fields):
        """Auto-pick the first metadata field yielding 2..MAX_CLASSES big-enough classes."""
        for field in all_fields:
            if any(bad in field.lower() for bad in SKIP_SUBSTRINGS):
                continue
            labels = self._labels_for_field(row_ids, sample_of, meta_of, field)
            big = [g for g, n in Counter(labels.values()).items() if n >= MIN_CLASS]
            if 2 <= len(big) <= MAX_CLASSES:
                return field, labels, big
        return None, None, None

    def fetch(self, spec: BioDatasetSpec) -> BioRawDataset:
        """Assemble the IPR functional matrix + the curated (or auto-picked) metadata label."""
        session = self._session()
        accession = spec.fetch_id

        endpoint = clinical_endpoint(spec, self.cache_dir.parent)
        table = self._ipr_table(session, accession)
        target_metadata = {}
        if endpoint is None:
            sample_of = self._sample_of(session, accession)
            field, labels = self._metadata_labels(session, spec, table, sample_of)
            rows = list(labels)
            samples = [sample_of[row] for row in rows]
            X = np.log1p(table.loc[rows]).reset_index(drop=True)
            y = pd.Series(list(labels.values()), name="target")
        else:
            cohort = endpoint["rows"]
            field = endpoint["target"]
            rows = [row["profile"] for row in cohort]
            samples = [row["sample"] for row in cohort]
            assert table.index.is_unique and len(samples) == len(set(samples)), (
                f"{spec.bio_id}: expected one unique assembly per sample"
            )
            counts = table.loc[rows]
            totals = counts.sum(axis=1, skipna=False)
            assert np.isfinite(totals).all() and totals.gt(0).all(), (
                f"{spec.bio_id}: invalid IPR abundance totals"
            )
            X = np.log1p(counts.div(totals, axis=0) * 1_000_000).reset_index(drop=True)
            y = pd.Series([row["label"] for row in cohort], name=field)
            target_metadata = {
                "clinical_release_sha256": spec.download_sha256,
                "clinical_sources": endpoint["sources"],
                "abundance_transform": "log1p(counts per million InterPro assignments)",
                "study_stage": [row["stage"] for row in cohort],
            }
        grouping = json.loads(GROUP_MAP_PATH.read_text())[accession]
        groups = biological_groups(X, samples, grouping["sample_groups"])
        n_classes = y.nunique()

        return BioRawDataset(
            bio_id=spec.bio_id,
            X=X,
            y=y,
            problem_type=spec.problem_type or ("binary" if n_classes == 2 else "multiclass"),
            license=spec.license or "public-domain (MGnify / EMBL-EBI)",
            source_url=f"https://www.ebi.ac.uk/metagenomics/studies/{accession}",
            citation=f"MGnify study {accession} (EMBL-EBI MGnify metagenomics resource)",
            metadata={
                "mgnify_accession": accession,
                "target_field": field,
                "n_classes": n_classes,
                "n_features": int(X.shape[1]),
                "grouping_version": GROUPING_VERSION,
                "grouping_sha256": grouping_digest(),
                "grouping_rule": grouping["rule"],
                "grouping_sources": grouping["sources"],
                "sample_accessions": samples,
                "profile_accessions": rows,
                "n_biological_groups": int(groups.nunique()),
                **target_metadata,
            },
            groups=groups,
        )

    def _metadata_labels(
        self, session, spec: BioDatasetSpec, table: pd.DataFrame, sample_of: dict[str, str]
    ) -> tuple[str, dict[str, str]]:
        meta_of = self._metadata_of(session, spec.fetch_id)
        all_fields = sorted({f for fields in meta_of.values() for f in fields})

        if spec.target is not None:
            field = spec.target
            labels = self._labels_for_field(table.index, sample_of, meta_of, field)
            big = [g for g, n in Counter(labels.values()).items() if n >= MIN_CLASS]
            assert 2 <= len(big) <= MAX_CLASSES, (
                f"{spec.bio_id}: target {field!r} yields {len(big)} usable classes "
                f"(need 2..{MAX_CLASSES}, each with >={MIN_CLASS} samples); fields: {all_fields}"
            )
        else:
            field, labels, big = self._pick_field(table.index, sample_of, meta_of, all_fields)
            assert field is not None, (
                f"{spec.bio_id}: no metadata field splits samples into 2..{MAX_CLASSES} "
                f"classes of >={MIN_CLASS}; fields: {all_fields}"
            )

        return field, {row: v for row, v in labels.items() if v in big}
