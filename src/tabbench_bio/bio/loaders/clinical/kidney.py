"""Biopsy-associated rejection from blood RNA in GSE175718."""

import numpy as np
import pandas as pd

from .tissue import geo_metadata

# Inferred repeat recipients, ordered with the preferred specimen first.
# Apply eligibility before choosing a sample. See docs/clinical.md.
_REPEAT_RECIPIENTS = {
    "D01": ("GSM5344869", "GSM5344736"),
    "D02": ("GSM5344974", "GSM5344926"),
    "D03": ("GSM5345007", "GSM5345010"),
    "D04": ("GSM5344681", "GSM5344633", "GSM5344797", "GSM5345003"),
    "D05": ("GSM5344983", "GSM5344987"),
    "D06": ("GSM5344651", "GSM5344874"),
    "D07": ("GSM5344919", "GSM5344864"),
    "D08": ("GSM5344741", "GSM5344924"),
    "D09": ("GSM5344901", "GSM5345000"),
    "D10": ("GSM5344826", "GSM5344785"),
    "D11": ("GSM5345005", "GSM5344888"),
    "D12": ("GSM5344744", "GSM5344713"),
    "D13": ("GSM5344769", "GSM5344662"),
    "D14": ("GSM5344709", "GSM5344774"),
    "D15": ("GSM5344689", "GSM5344661"),
    "D16": ("GSM5344775", "GSM5344945"),
    "D17": ("GSM5344893", "GSM5344755"),
    "D18": ("GSM5344841", "GSM5344763"),
    "D19": ("GSM5344784", "GSM5344814", "GSM5344891"),
    "D20": ("GSM5344646", "GSM5344791"),
    "D21": ("GSM5344935", "GSM5344688"),
    "D22": ("GSM5344872", "GSM5344838"),
    "D23": ("GSM5344827", "GSM5344683"),
    "D24": ("GSM5344804", "GSM5344933"),
    "D25": ("GSM5344972", "GSM5344932"),
    "D26": ("GSM5344941", "GSM5344835"),
    "D27": ("GSM5344816", "GSM5344963"),
}
_PLATES = {
    "GC080710": "710+713",
    "GC080711": "711",
    "GC080712": "712+715",
    "GC080713": "710+713",
    "GC080714": "714+716",
    "GC080715": "712+715",
    "GC080716": "714+716",
    "GC080717": "717",
}


def _one_per_patient(eligible):
    patient_id = eligible.to_series()
    drop = []
    for group, samples in _REPEAT_RECIPIENTS.items():
        present = [gsm for gsm in samples if gsm in eligible]
        patient_id.loc[present] = group
        drop.extend(present[1:])
    selected = patient_id.drop(drop)
    assert selected.is_unique
    return selected


def _kidney_labels(m):
    assert m[["ar", "abmrh", "tcmr"]].isin(["0", "1"]).all().all()
    rejection = m.ar.eq("1")
    assert rejection.equals(m.abmrh.eq("1") | m.tcmr.eq("1"))
    # GEO embeds a colon-delimited coding legend in the characteristic name.
    polyoma = m["polyoma (no"].str.extract(
        r"^0_viremia:1_pvan:2_unknown:3\): ([0-3])$", expand=False
    )
    assert polyoma.notna().all()
    keep = rejection | polyoma.eq("0")
    return rejection.loc[keep].astype(int)


def kidney_rejection(root):
    m = geo_metadata(root / "GSE175718_series_matrix.txt.gz")
    assert len(m) == 384 and m.title.is_unique
    assert m.title.str.fullmatch(r"GC08071[0-7]_[A-H]0[1-6]").all()
    assert _one_per_patient(m.index).size == 354
    y = _kidney_labels(m)
    assert len(y) == 311 and y.sum() == 136
    selected = _one_per_patient(y.index)
    y = y.loc[selected.index]
    assert len(y) == 290 and y.sum() == 120
    titles = m.loc[y.index, "title"]
    blocks = titles.str[:8].map(_PLATES)
    counts = pd.read_csv(root / "GSE175718_counts.csv.gz", index_col=0)
    assert counts.columns.is_unique and set(counts.columns) == set(m.title)
    # Both March-like names are ambiguous. Drop all four rows before normalization.
    ambiguous = counts.index.duplicated(keep=False)
    assert sorted(counts.index[ambiguous]) == ["1-Mar", "1-Mar", "2-Mar", "2-Mar"]
    X = counts.loc[~ambiguous, titles].T.set_axis(y.index)
    assert X.shape == (290, 58824) and (X >= 0).all().all()
    total = X.sum(axis=1)
    assert total.gt(0).all()
    return np.log1p(X.div(total, axis=0) * 1e6), y, blocks
