"""Fetch the clinical tasks from their original public releases."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tabbench_bio.bio.cache import default_bio_cache_dir
from tabbench_bio.bio.datasets import BioDatasetSpec
from tabbench_bio.bio.loaders.base import BioRawDataset
from tabbench_bio.io_utils import download_file

from .aml import aml
from .breast import breast_pcr
from .ehr import eicu
from .gbm import gbm_survival
from .icc import icc
from .kidney import kidney_rejection
from .metastasis import breast_metastasis
from .molecular import checkmate, crc, gains
from .pdac import pdac
from .preterm import dryad_token, preterm_birth
from .tissue import fibrosis

# Each cohort has one endpoint and one prespecified five-way partition.
RECIPES = {
    "pdac": (pdac, "death_365d", "binary", "study"),
    "crc": (crc, "crc", "binary", "country"),
    "eicu": (eicu, "hospital_death", "binary", "hospital_block"),
    "fibrosis": (fibrosis, "fibrosis_stage", "multiclass", "study"),
    "checkmate": (checkmate, "death_24m", "binary", "site_proxy_block"),
    "gains": (gains, "srs1", "binary", "plate_block"),
    "breast_pcr": (breast_pcr, "pcr", "binary", "study"),
    "icc": (icc, "survival_18m", "regression", "batch_block"),
    "aml": (aml, "log10_ic50_bounded", "regression", "sequencing_batch"),
    "gbm": (gbm_survival, "survival_24m", "regression", "cohort"),
    "metastasis": (breast_metastasis, "distant_metastasis_5y", "binary", "study"),
    "preterm": (preterm_birth, "preterm", "binary", "site"),
    "kidney": (kidney_rejection, "acute_rejection", "binary", "plate_block"),
}


def _assemble(spec, X, y, groups):
    """Check identity before erasing source IDs and outcome-correlated row ordering."""
    assert X.index.is_unique and X.index.notna().all() and X.columns.is_unique
    assert X.index.equals(y.index) and X.index.equals(groups.index), "Misaligned clinical rows"
    assert not groups.isna().any() and groups.nunique() == 5, "Expected five clinical groups"
    assert not y.isna().any() and np.isfinite(y).all()
    assert spec.target not in X and spec.group_column not in X
    spec.validate_target(y)
    if spec.is_classification:
        assert (pd.crosstab(groups, y) > 0).all().all(), "Class missing from a clinical group"
    X = X.astype("float32")
    assert not np.isinf(X.to_numpy()).any() and X.notna().any(axis=1).all()
    assert not X.duplicated().any(), "Duplicate clinical feature profiles"
    order = np.random.default_rng(42).permutation(len(X))
    return BioRawDataset(
        bio_id=spec.bio_id,
        X=X.iloc[order].reset_index(drop=True),
        y=y.iloc[order].reset_index(drop=True).rename(spec.target),
        groups=groups.iloc[order].reset_index(drop=True).rename(spec.group_column),
        problem_type=spec.problem_type,
        license=spec.license,
        source_url=spec.source_url,
        citation=spec.citation,
        metadata={
            "target": spec.target,
            "split_unit": spec.group_column,
            "group_sizes": groups.value_counts().sort_index().to_dict(),
            "n_features": X.shape[1],
            "notes": spec.notes,
        },
    )


class ClinicalLoader:
    def __init__(self, *, cache_dir: Path | None = None):
        self.cache_dir = cache_dir or default_bio_cache_dir() / "clinical_raw"

    def fetch(self, spec: BioDatasetSpec) -> BioRawDataset:
        build, target, problem, group = RECIPES[spec.fetch_id]
        if (spec.target, spec.problem_type, spec.group_column) != (target, problem, group):
            raise ValueError(f"{spec.bio_id}: expected {target}, {problem}, grouped by {group}")
        assert spec.download_files
        root = self.cache_dir / spec.fetch_id
        for name, asset in spec.download_files.items():
            path = root / name
            token = None
            if spec.fetch_id == "preterm" and not path.is_file():
                if not asset["url"].startswith("https://datadryad.org/api/v2/files/"):
                    raise ValueError("Dryad credentials require a Dryad file URL")
                token = dryad_token()
            download_file(destination=path, timeout=600, bearer_token=token, **asset)
        return _assemble(spec, *build(root))
