"""Five-year distant metastasis in untreated, node-negative MetaGxBreast cohorts."""

import warnings

import pandas as pd
import rdata

# MetaGxBreast converted the original month/year records using different conventions.
_FIVE_YEARS = {"VDX": 1825, "TRANSBIG": 1826, "MAINZ": 1800, "NKI": 1826, "UNT": 1825}


def _metastasis_labels(p, study):
    eligible = p.N.eq(0) & p.treatment.eq("untreated")
    if study == "TRANSBIG":
        # Oxford and KI also recruited into UNT. Keep both institutions in UNT only.
        eligible &= ~p.sample_name.str.startswith(("VDXOXFU", "VDXKIU"))
    m = p.loc[eligible & p.dmfs_days.notna() & p.dmfs_status.notna()]
    assert m.sample_name.notna().all() and m.sample_name.is_unique
    assert m.dmfs_status.isin(["recurrence", "norecurrence"]).all() and m.dmfs_days.gt(0).all()
    horizon = _FIVE_YEARS[study]
    event = m.dmfs_status.eq("recurrence")
    known = event | m.dmfs_days.ge(horizon)
    return (event & m.dmfs_days.le(horizon)).loc[known].astype(int)


def _cohort(path, study):
    # rdata preserves the S4 slots as namespaces without Bioconductor constructors.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message='Missing constructor for R class "(ExpressionSet|AnnotatedDataFrame|MIAME|Versions)"',
        )
        obj = rdata.read_rda(path)[study]
    expression = obj.assayData["exprs"]
    patients = obj.phenoData.data
    genes = obj.featureData.data["EntrezGene.ID"].astype("string")
    assert patients.index.is_unique and patients.index.equals(expression.get_index("dim_1"))
    assert genes.index.is_unique and genes.index.equals(expression.get_index("dim_0"))
    y = _metastasis_labels(patients, study)
    probes = pd.DataFrame(expression.values, index=genes.index, columns=patients.index)
    X = probes[y.index].groupby(genes).median().T
    X.index = y.index = study + ":" + patients.loc[y.index, "sample_name"].to_numpy()
    return X, y


def breast_metastasis(root):
    frames, labels, groups = [], [], []
    for study in _FIVE_YEARS:
        X, y = _cohort(root / f"{study}.rda", study)
        frames.append(X)
        labels.append(y)
        groups.append(pd.Series(study, index=y.index))

    # Intersect annotations, keeping observed and missing values on the same panel.
    panel = pd.concat(frames, join="inner", verify_integrity=True).sort_index(axis=1)
    y = pd.concat(labels)
    assert panel.shape == (895, 10504) and y.sum() == 224
    assert panel.columns.str.fullmatch(r"[1-9][0-9]*").all()
    return panel.rank(axis=1, pct=True).add_prefix("Entrez_"), y, pd.concat(groups)
