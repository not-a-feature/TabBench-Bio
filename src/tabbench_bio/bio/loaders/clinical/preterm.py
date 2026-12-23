"""Maternal plasma proteins and preterm birth in AMANHI and GAPPS."""

import os
import sys

import numpy as np
import pandas as pd

if sys.platform == "win32":
    from keyring.backends.Windows import WinVaultKeyring


def dryad_token():
    if "DRYAD_TOKEN" in os.environ:
        token = os.environ["DRYAD_TOKEN"].strip()
    elif sys.platform == "win32":
        token = WinVaultKeyring().get_password("TabBench-Bio/Dryad", "api-token")
    else:
        token = None
    if not token:
        raise RuntimeError(
            "Preterm birth requires DRYAD_TOKEN or the three verified files from "
            "https://doi.org/10.5061/dryad.gqnk98srt in clinical_raw/preterm/"
        )
    return token


_SITES = {
    "AMANHIB": "Sylhet",
    "AMANHIP": "Karachi",
    "AMANHIT": "Pemba",
    "GAPPSB": "Matlab",
    "GAPPSZ": "Lusaka",
}


def _preterm_labels(age_weeks, weeks_to_birth):
    assert age_weeks.index.equals(weeks_to_birth.index)
    assert age_weeks.gt(0).all() and weeks_to_birth.ge(0).all()
    # Both times are fractional weeks rounded in the deposit. Recover whole days.
    days = 7 * (age_weeks + weeks_to_birth)
    assert np.isfinite(days).all() and np.allclose(days, days.round(), rtol=0, atol=1e-5)
    return days.round().lt(37 * 7).astype(int)


def preterm_birth(root):
    clinical = pd.read_csv(root / "clinical_targets.csv", index_col="ORIG_ID")
    key = pd.read_csv(root / "multiomics_feature_key.csv")
    proteins = key.loc[key.Dataset.eq("Proteome")].set_index("Feature").Name
    assert len(proteins) == 1196 and proteins.index.is_unique and proteins.notna().all()
    assert {"GA_AT_SAMPLE", "SAMPLE_TO_BIRTH", "Site", "ORIG_ID"}.isdisjoint(proteins.index)
    features = pd.read_csv(
        root / "feature_table.csv",
        index_col="ORIG_ID",
        usecols=["ORIG_ID", "GA_AT_SAMPLE", *proteins.index],
    )
    assert clinical.index.is_unique and features.index.is_unique
    assert len(clinical) == 231 and set(features.index) == set(clinical.index)
    features = features.loc[clinical.index]
    y = _preterm_labels(features.GA_AT_SAMPLE, clinical.SAMPLE_TO_BIRTH)
    assert set(clinical.Site) == set(_SITES) and y.sum() == 113

    # Average replicate assays within each woman. Timing and other omics stay out.
    X = features[proteins.index].T.groupby(proteins).mean().T
    assert X.shape == (231, 1161) and np.isfinite(X.to_numpy()).all()
    return X, y, clinical.Site.map(_SITES)
