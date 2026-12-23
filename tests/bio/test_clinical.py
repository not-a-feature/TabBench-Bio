"""Network-free protocol checks and an opt-in audit of the actual source releases."""

import gzip
import hashlib
import json
import os
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from urllib.request import HTTPRedirectHandler

import numpy as np
import pandas as pd
import pytest

from tabbench_bio.benchmark import TabBenchBio
from tabbench_bio.bio.adapter import bio_raw_to_dataset, load_bio_dataset
from tabbench_bio.bio.datasets import get_spec, resolve_dataset_names, runnable_specs
from tabbench_bio.bio.fingerprint import spec_fingerprint
from tabbench_bio.bio.loaders import get_loader
from tabbench_bio.bio.loaders.clinical import RECIPES, ClinicalLoader, _assemble
from tabbench_bio.bio.loaders.clinical.ehr import (
    _admissions,
    _blood_pressure,
    _event_codes,
    _indicators,
    _last_labs,
    site_blocks,
)
from tabbench_bio.bio.loaders.clinical.kidney import _kidney_labels, _one_per_patient
from tabbench_bio.bio.loaders.clinical.metastasis import _metastasis_labels
from tabbench_bio.bio.loaders.clinical.molecular import _checkmate_blocks, _survival
from tabbench_bio.bio.loaders.clinical.pdac import (
    _MANIFESTS,
    _deduplicate_counts,
    _eligible_specimen,
    _manifest,
    _verify,
)
from tabbench_bio.bio.loaders.clinical.preterm import _preterm_labels
from tabbench_bio.bio.loaders.clinical.tissue import (
    expression_panel,
    gene_map,
    geo_metadata,
)
from tabbench_bio.bio.sample_order import sample_order_fingerprint
from tabbench_bio.dashboard import add_dataset_sources
from tabbench_bio.dashboard_data import dataset_metadata, modality_memberships
from tabbench_bio.site import _dataset_overview, _samples_features_figdata
from tabbench_bio.tuning import selection_split

# Raw widths after encoding. The benchmark learns a narrower set in each training fold.
EXPECTED = {
    "Clinical-PDAC-OS1y": (528, 17747, 172),
    "Clinical-CRC": (957, 898, 483),
    "Clinical-eICU": (1631, 587, 137),
    "Clinical-NAFLD-Fibrosis": (550, 15828, [107, 151, 137, 110, 45]),
    "Clinical-Breast-DM5y": (895, 10504, 224),
    "Clinical-Preterm-Birth": (231, 1161, 113),
    "Clinical-Kidney-Rejection": (290, 58824, 120),
    "Clinical-GAinS-SRS1": (477, 2760, 271),
    "Clinical-Breast-pCR": (971, 12502, 222),
    # Checksums of the independently audited block and target pairs after shuffling.
    "Clinical-ICC-OS18m": (
        270,
        7211,
        "81284749b353c78baa13d90ea8f444ac82c4d88d21e693382a9618bf627d57e4",
    ),
    "AML-Cytarabine": (
        380,
        19721,
        "9deefab27a52db1b60a723e7405cc9e5461f2473b9b07d18c9794a490e475f7b",
    ),
    "Clinical-GBM-OS24m": (
        502,
        18767,
        "7da704dadfbd126cc331f8d886f6e684c445a329c4a886bd6f0a2d710ea33d8f",
    ),
}


# Fix the sample order of the new endpoints as well as the per-fold counts.
_GROUP_LABEL_SHA256 = {
    "metastasis": "d0b2793231f159fde7b53dacd9e5201dd00f0832fe0cf99f6e67767c02800165",
    "preterm": "52d28e09a52060c98f6e7902dc92fdc147436bf7cf2b50b0d93b82003e7ae1b8",
    "kidney": "7701a75dc46a6dbda0bc1b79686aa79e0a2169bc873b4f71a4aa095e03aeb6ec",
}


def test_remaining_original_datasets_keep_their_order_and_cache_identities():
    # All 54 tasks retained from 3.2.0, including GBM and the corrected TDC splits.
    # Include task order, raw cache and TCGA alignment identities.
    roster = [
        [
            (name, spec_fingerprint(get_spec(name)), sample_order_fingerprint(name))
            for name in resolve_dataset_names(None, task)
            if name
            not in {"Clinical-Breast-DM5y", "Clinical-Preterm-Birth", "Clinical-Kidney-Rejection"}
        ]
        for task in ("classification", "regression")
    ]
    assert [len(names) for names in roster] == [38, 16]
    assert hashlib.sha256(json.dumps(roster).encode()).hexdigest() == (
        "6fde5978e93325c70e1948a5d6fab577bb980837a937b02137509720f6fdc7d4"
    )


def test_clinical_roster_is_a_second_modality_without_new_primary_categories():
    specs = [s for s in runnable_specs() if s.source == "clinical"]
    assert {s.bio_id for s in specs} == set(EXPECTED)
    assert all(s.clinical for s in specs)
    aml = get_spec("AML-Cytarabine")
    assert aml.modalities == ("Gene expression", "Clinical")
    assert spec_fingerprint(aml) == spec_fingerprint(replace(aml, clinical=False))
    assert {s.bio_id for s in specs if not s.is_classification} == {
        "Clinical-ICC-OS18m",
        "AML-Cytarabine",
        "Clinical-GBM-OS24m",
    }
    # Keep the retired reader available for an explicit historical registry.
    assert {s.fetch_id for s in specs} == RECIPES.keys() - {"checkmate"}
    cfg = {
        "datasets_classification": [s.bio_id for s in specs if s.is_classification],
        "datasets_regression": [s.bio_id for s in specs if not s.is_classification],
    }
    rows = dataset_metadata({"grid": cfg})
    assert len(rows) == len(specs) == 12
    sources = {r["dataset_id"]: r["source_links"] for r in rows if "source_links" in r}
    assert set(sources) == {
        "Clinical-Breast-pCR",
        "Clinical-CRC",
        "Clinical-NAFLD-Fibrosis",
        "Clinical-PDAC-OS1y",
        "Clinical-ICC-OS18m",
        "AML-Cytarabine",
        "Clinical-GBM-OS24m",
    }
    for name, links in sources.items():
        spec = get_spec(name)
        expected_sources = 2 if spec.fetch_id in {"icc", "aml"} else 5
        if spec.fetch_id == "gbm":
            expected_sources = 4
        assert len(set(links.values())) == len(links) == expected_sources
        if name == "Clinical-CRC":
            assert all(url.endswith(f"/bioproject/{acc}") for acc, url in links.items())
        else:
            assert spec.source_url in links.values()
        series = {f.split("_")[0].split(".")[0] for f in spec.download_files if f.startswith("GSE")}
        assert {k for k in links if k.startswith("GSE")} == series
        assert all(links[k].endswith(f"acc={k}") for k in series)
    existing = {s.modalities[0] for s in runnable_specs() if s.source != "clinical"}
    for name, modalities in modality_memberships(rows).items():
        spec = get_spec(name)
        assert modalities[0] in existing and tuple(modalities) == spec.modalities
        assert not spec.redistributable and spec.license and spec.citation
        assert spec.download_files and all(
            a["algorithm"] == "sha256" for a in spec.download_files.values()
        )
        assert isinstance(get_loader(spec), ClinicalLoader)
        assert (spec.target, spec.problem_type, spec.group_column) == RECIPES[spec.fetch_id][1:]


def test_clinical_recipe_rejects_a_different_endpoint_before_download(tmp_path):
    spec = replace(get_spec("Clinical-CRC"), target="age")
    with pytest.raises(ValueError, match="expected crc"):
        get_loader(spec, cache_dir=tmp_path).fetch(spec)


@pytest.mark.parametrize(
    "name,source",
    [
        ("Clinical-Breast-DM5y", "MetaGxBreast"),
        ("Clinical-Preterm-Birth", "Dryad"),
        ("Clinical-Kidney-Rejection", "GEO"),
    ],
)
def test_clinical_source_uses_the_original_collection(name, source):
    cfg = {"datasets_classification": [name], "datasets_regression": []}
    (row,) = dataset_metadata({"grid": cfg})
    add_dataset_sources(row)
    assert row["repositories"] == {source: get_spec(name).source_url}


@pytest.mark.parametrize(
    "study,horizon",
    [("MAINZ", 1800), ("VDX", 1825), ("UNT", 1825), ("NKI", 1826), ("TRANSBIG", 1826)],
)
def test_metastasis_horizon_and_institution_overlap(study, horizon):
    patients = pd.DataFrame(
        {
            "N": [0] * 8 + [1, 0],
            "treatment": ["untreated"] * 9 + ["chemotherapy"],
            "sample_name": ["a", "b", "c", "d", "e", "f", "VDXOXFU1", "VDXKIU2", "i", "j"],
            "dmfs_days": [horizon - 1, horizon, horizon, horizon + 1, 10, np.nan, 40, 50, 60, 70],
            "dmfs_status": ["norecurrence", "norecurrence", "recurrence", "recurrence", None]
            + ["recurrence"] * 5,
        }
    )
    expected = {1: 0, 2: 1, 3: 0}
    if study != "TRANSBIG":
        expected.update({6: 1, 7: 1})
    assert _metastasis_labels(patients, study).to_dict() == expected


def test_preterm_uses_completed_days_and_requires_aligned_samples():
    age = pd.Series([20.0] * 3)
    remaining = pd.Series([16.857142857, 16.999999999, 17.142857143])
    assert _preterm_labels(age, remaining).tolist() == [1, 0, 0]
    with pytest.raises(AssertionError):
        _preterm_labels(age, remaining.iloc[::-1])
    with pytest.raises(AssertionError):
        _preterm_labels(age, remaining.mask(remaining.index == 2))


def test_dryad_token_only_reaches_original_download(monkeypatch, tmp_path):
    calls = []

    def open_file(req, timeout):
        calls.append(req.full_url)
        assert req.get_header("Authorization") == "Bearer fixture"
        redirected = HTTPRedirectHandler().redirect_request(
            req, None, 302, "", {}, "https://storage.example/file"
        )
        assert not redirected.has_header("Authorization")
        return BytesIO(b"data")

    monkeypatch.setattr("tabbench_bio.io_utils.urlopen", open_file)
    monkeypatch.setenv("DRYAD_TOKEN", "fixture")
    spec = get_spec("Clinical-Preterm-Birth")
    asset = dict(
        spec.download_files["feature_table.csv"], checksum=hashlib.sha256(b"data").hexdigest()
    )
    spec = replace(spec, download_files={"feature_table.csv": asset})
    loader = ClinicalLoader(cache_dir=tmp_path)
    with pytest.raises(ValueError, match="Dryad file URL"):
        loader.fetch(
            replace(spec, download_files={"file.csv": dict(asset, url="https://example.org/")})
        )
    # Stub only the parsing step so the real download and cache checks run.
    frame = pd.DataFrame({"assay": range(10)})
    batches = pd.Series(np.repeat(range(5), 2))
    monkeypatch.setitem(
        RECIPES,
        "preterm",
        (lambda root: (frame, frame.assay % 2, batches), *RECIPES["preterm"][1:]),
    )
    loader.fetch(spec)
    monkeypatch.setenv("DRYAD_TOKEN", "")
    loader.fetch(spec)
    assert calls == [asset["url"]]
    with pytest.raises(RuntimeError, match="DRYAD_TOKEN"):
        ClinicalLoader(cache_dir=tmp_path / "empty").fetch(spec)


def test_kidney_polyoma_eligibility():
    m = pd.DataFrame(
        {
            "ar": list("001101"),
            "abmrh": list("001001"),
            "tcmr": list("000101"),
            "polyoma (no": ["0_viremia:1_pvan:2_unknown:3): " + code for code in "023100"],
        },
        index=["a", "b", "c", "d", "GC080710_H03", "GC080711_B05"],
    )
    assert _kidney_labels(m).to_dict() == {
        "a": 0,
        "c": 1,
        "d": 1,
        "GC080710_H03": 0,
        "GC080711_B05": 1,
    }
    m.loc["d", "ar"] = "0"
    with pytest.raises(AssertionError):
        _kidney_labels(m)


def test_kidney_recipient_selection_uses_eligible_samples_and_preserves_order():
    samples = pd.Index([f"GSM{i}" for i in range(5344633, 5345017)])
    selected = _one_per_patient(samples)
    assert selected.is_unique and len(selected) == 354
    assert selected["GSM5344681"] == "D04"
    assert selected["GSM5344651"] == "D06"
    assert selected["GSM5344816"] == "D27"
    assert selected["GSM5344677"] == "GSM5344677"
    pd.testing.assert_series_equal(selected, _one_per_patient(samples[::-1])[::-1])
    eligible = samples.drop(["GSM5344869", "GSM5344775", "GSM5344872", "GSM5344941"])
    task = _one_per_patient(eligible)
    assert task.loc[["GSM5344736", "GSM5344945", "GSM5344838", "GSM5344835"]].tolist() == [
        "D01",
        "D16",
        "D22",
        "D26",
    ]


def test_legacy_positioning_uses_primary_modality_and_a_separate_clinical_flag(tmp_path):
    rows = _dataset_overview(str(tmp_path), {"cache_dir": str(tmp_path)}, ["Clinical-CRC"], {})
    assert rows[0]["Type"] == "Metagenomics" and rows[0]["Clinical"] == "Yes"
    rows[0].update({"# Samples": 957, "# Features": 898})
    figure = _samples_features_figdata(rows)
    assert list(figure["modality_colors"]) == ["Metagenomics"]
    assert len(figure["points"]) == 1 and figure["points"][0]["clinical"]


def test_anonymous_shuffle_preserves_alignment_and_five_group_class_support():
    spec = get_spec("Clinical-CRC")
    index = pd.Index([f"person_{i}" for i in range(10)])
    X = pd.DataFrame({"assay": np.arange(10)}, index=index)
    y = X.assay % 2
    g = X.assay // 2
    raw = _assemble(spec, X, y, g)
    assert raw.X.index.equals(pd.RangeIndex(10))
    assert raw.X.assay.tolist() != list(range(10))
    assert raw.X.equals(_assemble(spec, X, y, g).X)
    assert np.array_equal(raw.y, raw.X.assay % 2)
    assert np.array_equal(raw.groups, raw.X.assay // 2)
    with pytest.raises(AssertionError, match="Misaligned"):
        _assemble(spec, X, y.iloc[::-1], g)
    with pytest.raises(AssertionError, match="five"):
        _assemble(spec, X, y, g.clip(upper=3))
    with pytest.raises(AssertionError, match="Class missing"):
        _assemble(spec, X, y.mask(g.eq(0), 0), g)
    with pytest.raises(AssertionError, match="Duplicate clinical"):
        _assemble(spec, X.assign(assay=0), y, g)


def test_survival_requires_known_outcome_and_preserves_cutoff():
    times = pd.Series([365, 366, 365, 366, 200, 400, 0, np.nan, -1])
    statuses = pd.Series(
        ["dead", "dead", "alive", "alive", "alive", "unknown", "dead", "dead", "dead"]
    )
    assert _survival(statuses, times, 365).to_dict() == {0: 1, 1: 0, 3: 0}


def test_icgc_eligibility_requires_pathology_and_checks_timing_before_ranking():
    s = SimpleNamespace(
        specimen_type="Primary tumour - solid tissue",
        tumour_confirmed="no",
        tumour_histological_type="",
        specimen_interval="90",
        specimen_donor_treatment_type="no treatment",
    )
    assert not _eligible_specimen(s, "C25")
    s.tumour_histological_type = "Pancreatic Ductal Adenocarcinoma"
    assert _eligible_specimen(s, "C25")
    assert not _eligible_specimen(s, "Periampullary")
    s.tumour_confirmed = "yes"
    s.specimen_interval = "91"
    assert not _eligible_specimen(s, "C25")
    s.specimen_interval = ""
    s.specimen_donor_treatment_type = "chemotherapy"
    assert not _eligible_specimen(s, "C25")
    s.specimen_donor_treatment_type = "surgery"
    s.tumour_histological_type = "Acinar Cell Carcinoma"
    assert not _eligible_specimen(s, "C25")
    s.specimen_type = "Metastasis"
    s.tumour_histological_type = ""
    assert not _eligible_specimen(s, "C25")


def test_canadian_reads_deduplicated_before_sum_and_conflicts_fail_closed():
    frame = pd.DataFrame(
        {
            "icgc_sample_id": ["s"] * 4,
            "analysis_id": ["a", "a", "b", "b"],
            "raw_data_accession": ["r", "r", "other", "other"],
            "gene_id": ["gene", "gene", "gene", "ENSG00000054654"],
            "raw_read_count": [7, 7, 3, 500],
        }
    )
    assert _deduplicate_counts(frame).to_dict() == {"gene": 10}
    frame.loc[0, "raw_read_count"] = 20
    with pytest.raises(AssertionError, match="Conflicting"):
        _deduplicate_counts(frame)
    with pytest.raises(ValueError, match="manifest changed"):
        _verify("PACA-CA", {"unexpected": "file"})


def test_private_manifest_cache_offline_rebuild_and_tamper_detection(tmp_path, monkeypatch):
    records = {"verified": "file"}
    digest = hashlib.sha256(json.dumps(records).encode()).hexdigest()
    monkeypatch.setitem(_MANIFESTS, "mock", digest)
    assert _manifest(tmp_path, "mock", lambda project: records) == records
    assert _manifest(tmp_path, "mock", pytest.fail) == records
    (tmp_path / f"mock-{digest}.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest changed"):
        _manifest(tmp_path, "mock", pytest.fail)


def test_expression_panel_intersects_before_normalization():
    a = pd.DataFrame({"large": [1e6], "shared": [3], "other": [1]}, index=["a"])
    b = pd.DataFrame({"other": [2], "shared": [6]}, index=["b"])
    X, y, groups = expression_panel(
        {"A": (a, pd.Series([0], index=a.index)), "B": (b, pd.Series([1], index=b.index))}
    )
    assert X.columns.tolist() == ["other", "shared"]
    np.testing.assert_allclose(X, np.log1p([[250000, 750000], [250000, 750000]]))
    assert X.index.equals(y.index) and X.index.equals(groups.index)


def test_geo_characteristics_follow_each_sample_and_reject_conflicts(tmp_path):
    path = tmp_path / "matrix.gz"
    header = (
        "!Sample_geo_accession\tA\tB\n"
        "!Sample_characteristics_ch1\tAge: 21\tstatus: stage: 1\n"
        "!Sample_characteristics_ch1\tstatus: stage: 2\tage: 35\n"
        "!Sample_characteristics_ch1\tother: value\t\n"
    )
    with gzip.open(path, "wt") as f:
        f.write(header)
    m = geo_metadata(path)
    assert m.age.tolist() == ["21", "35"]
    assert m.status.tolist() == ["stage: 2", "stage: 1"]
    assert pd.isna(m.at["B", "other"])
    with gzip.open(path, "wt") as f:
        f.write(header + "!Sample_characteristics_ch1\tAge: 99\t\n")
    with pytest.raises(AssertionError, match="Conflicting GEO"):
        geo_metadata(path)


def test_gene_map_drops_ambiguous_withdrawn_and_empty_ids_before_coding_filter(tmp_path):
    (tmp_path / "hgnc.txt").write_text(
        "symbol\tentrez_id\tensembl_gene_id\tlocus_group\tstatus\n"
        "A\t1\tambiguous\tprotein-coding gene\tApproved\n"
        "B\t2\tambiguous\tother\tApproved\n"
        "C\t3\tunique\tprotein-coding gene\tApproved\n"
        "D\t4\t\tprotein-coding gene\tApproved\n"
        "E\t5\told\tprotein-coding gene\tWithdrawn\n"
    )
    assert gene_map(tmp_path, "ensembl_gene_id", coding=True).to_dict() == {"unique": "C"}


def test_mortality_contradiction_can_be_in_a_later_icu_stay():
    patient = pd.DataFrame(
        {
            "patientunitstayid": [10, 11, 12, 13, 14, 15],
            "patienthealthsystemstayid": [1, 1, 2, 3, 4, 5],
            "uniquepid": [1, 1, 2, 3, 4, 5],
            "unitvisitnumber": [1, 2, 1, 1, 1, 1],
            "unitdischargestatus": ["Alive", "Expired", "Alive", "Alive", "Alive", "Alive"],
            "hospitaldischargestatus": "Alive",
            "hospitaldischargeyear": 2015,
            "hospitaladmitoffset": [0, 0, 0, 1, 0, 0],
            "age": "50",
            "unitdischargeoffset": [400, 500, 360, 400, 501, 361],
            "hospitaldischargeoffset": 500,
        }
    )
    assert _admissions(patient).index.tolist() == [15]


def test_six_hour_landmark_tests_collection_and_revision_and_vital_order():
    lab = pd.DataFrame(
        {
            "patientunitstayid": 1,
            "labname": "K",
            "labid": range(5),
            "labresultoffset": [200, 100, 300, 380, -1441],
            "labresultrevisedoffset": [360, 100, 361, 350, 10],
            "labresult": [4, 3, 9, 10, 11],
        }
    )
    assert _last_labs(lab).loc[1, "lab_K"] == 4
    vitals = pd.DataFrame(
        {
            "patientunitstayid": 1,
            "vitalaperiodicid": range(4),
            "observationoffset": [360, 0, 361, 359],
            "noninvasivesystolic": [140, 120, 190, 50],
            "noninvasivediastolic": 80,
            "noninvasivemean": 100,
        }
    )
    assert _blood_pressure(vitals).loc[1, "noninvasivesystolic_last"] == 140
    vitals["noninvasivesystolic"] = [80, 120, 190, 50]
    vitals["noninvasivemean"] = [80, 125, 100, 100]
    record = _blood_pressure(vitals).loc[1]
    assert record.noninvasivesystolic_last == 120
    assert np.isnan(record.noninvasivemean_last)


def test_hospital_assignment_is_order_independent_and_preserves_whole_sites():
    sites = pd.Series([1, 1, 2, 3, 4, 5, 6, 6])
    blocks = site_blocks(sites, prefix="hospital_block")
    assert blocks.nunique() == 5 and blocks.groupby(sites).nunique().eq(1).all()
    assert blocks.equals(site_blocks(sites.iloc[::-1], prefix="hospital_block").sort_index())


def test_checkmate_keeps_centres_intact_and_balances_each_region():
    sites = pd.Series(np.repeat(range(1, 11), 2))
    patient = pd.Series([f"CA209025-{site}-{i}" for i, site in enumerate(sites, 1)])
    # Interleave the codes so balancing by size alone would mix up the regional quotas.
    region = sites.isin([5, 7, 8, 9, 10]).map({True: "A", False: "B"})
    blocks = _checkmate_blocks(patient, region)
    assert blocks.nunique() == 5 and blocks.groupby(sites).nunique().eq(1).all()
    assert pd.crosstab(blocks, region).eq(2).all().all()
    reversed_blocks = _checkmate_blocks(patient.iloc[::-1], region.iloc[::-1])
    pd.testing.assert_series_equal(blocks, reversed_blocks.sort_index())
    with pytest.raises(AssertionError, match="region"):
        _checkmate_blocks(patient, region.mask(region.index == 0, "A"))
    with pytest.raises(AssertionError, match="subject ID"):
        _checkmate_blocks(patient.mask(patient.index == 0, "CA209025-1"), region)


def test_full_paths_distinguish_repeated_leaf_names_and_absent_records():
    frame = pd.DataFrame(
        {
            "patientunitstayid": [1, 1, 2, 3],
            "path": ["cardiac/multiple", "cardiac/multiple", "lung/multiple", "No Health Problems"],
        }
    )
    codes = _event_codes(frame, "path", "history", pd.Index([1, 2, 3, 4]))
    assert codes["history_cardiac/multiple"].tolist() == [1, 0, 0, 0]
    assert codes["history_lung/multiple"].tolist() == [0, 1, 0, 0]
    assert codes["history_No Health Problems"].tolist() == [0, 0, 1, 0]
    assert codes.history_recorded.tolist() == [1, 1, 1, 0]


@pytest.mark.parametrize("fold", [1, 4])
def test_small_grouped_regression_holdout_retries_singleton_group(fold):
    # The first draw for these seeds holds out group 3 or 0, each with a single row.
    g = pd.Series(np.repeat([0, 1, 2, 3], [1, 8, 10, 1]))
    sample = pd.DataFrame({"target": np.arange(len(g), dtype=float)})
    spec = {"validation_fraction": 0.2, "seed": fold}
    inner, valid = selection_split(sample, g, spec, False)
    assert min(len(inner), len(valid)) >= 2
    assert set(g.iloc[inner]).isdisjoint(g.iloc[valid])
    assert sorted([*inner, *valid]) == list(range(20))
    for a, b in zip((inner, valid), selection_split(sample, g, spec, False), strict=True):
        np.testing.assert_array_equal(a, b)


def test_grouped_regression_rejects_impossible_split():
    frame = pd.DataFrame({"target": range(20)})
    with pytest.raises(AssertionError, match="too small"):
        selection_split(
            frame, pd.Series([0] * 19 + [1]), {"seed": 1, "validation_fraction": 0.2}, False
        )


def test_small_training_draw_keeps_class_quotas_and_allows_grouped_tuning(tmp_path):
    name = "Clinical-eICU"
    bench = TabBenchBio([name], [], cache_dir=str(tmp_path), train_subsample=20, random_state=0)
    train = pd.DataFrame({"target": [0] * 54 + [1] * 6})
    groups = pd.Series(["a", "b", "c"] * 20)
    bench._training_groups[name] = groups
    # The standard draw puts both positives in group c.
    first = train.loc[train.target == 1].sample(n=2, random_state=0)
    assert groups.loc[first.index].nunique() == 1
    sample = bench._subsample_train(train, name + "_0")
    assert sample.target.value_counts().to_dict() == {0: 18, 1: 2}
    assert groups.loc[sample.index[sample.target == 1]].nunique() == 2
    changed = train.copy()
    changed.insert(0, "assay", np.arange(len(train)))
    assert sample.index.equals(bench._subsample_train(changed, name + "_0").index)


def test_indicators_preserve_missingness_and_test_only_codes_are_dropped(tmp_path):
    frame = pd.DataFrame({"category": ["A", "B", None, "C"], "lab": [1, 2, 3, 4]})
    X = _indicators(frame, ["category"])
    assert X.loc[2].drop("lab").isna().all()
    X["target"] = [0, 1, 1, 0]
    bench = TabBenchBio(["Clinical-eICU"], [], cache_dir=str(tmp_path))
    train, test = bench._fit_apply_features(X.iloc[:3], X.iloc[3:], "Clinical-eICU_0")
    assert train.columns.equals(test.columns)
    assert "category_C" not in train and "category_B" in train


def test_existing_grouped_task_keeps_original_draw_and_constant_features(tmp_path):
    name = "TCGA-BRCA-Histology"
    key = name + "_0"
    bench = TabBenchBio(
        [name, "Clinical-eICU"],
        [],
        cache_dir=str(tmp_path),
        train_subsample=20,
        random_state=0,
        bio_max_features=3,
    )
    bench._training_groups[name] = pd.Series(["a", "b", "c"] * 20)
    frame = pd.DataFrame(
        {
            "a": np.arange(60),
            "b": np.arange(60) + 1,
            "constant": 0,
            "c": np.arange(60) + 2,
            "d": np.arange(60) + 3,
            "missing": np.nan,
            "target": [0] * 54 + [1] * 6,
        }
    )
    # With the pre-extension draw, both positives belong to one group. Only
    # clinical recipes may retry that draw or remove a training constant.
    draw = bench._subsample_train(frame, key)
    expected = [59, 33, 56, 45, 4, 7, 32, 22, 11, 48, 2, 31, 30, 42, 37, 10, 26, 53, 38, 28]
    assert draw.index.tolist() == expected
    held_out = frame.drop(draw.index)
    train, test = bench._fit_apply_features(draw, held_out, key)
    columns = ["constant", "c", "d", "target"]
    pd.testing.assert_frame_equal(train, draw[columns])
    pd.testing.assert_frame_equal(test, held_out[columns])


@pytest.mark.skipif("TABBENCH_CLINICAL_CACHE" not in os.environ, reason="opt-in source audit")
@pytest.mark.parametrize("name", EXPECTED)
def test_clinical_release(name):
    """Cold cache downloads multiple GB. Reuse a verified source cache when available."""
    root = os.environ["TABBENCH_CLINICAL_CACHE"]
    spec = get_spec(name)
    raw = load_bio_dataset(name, cache_dir=root)
    n, p, labels = EXPECTED[name]
    assert raw.X.shape == (n, p) and raw.X.columns.is_unique
    assert raw.X.index.equals(raw.y.index) and raw.X.index.equals(raw.groups.index)
    assert not raw.X.duplicated().any()
    assert raw.groups.nunique() == 5 and raw.groups.notna().all()
    assert np.isfinite(raw.y).all() and not np.isinf(raw.X.to_numpy()).any()
    if spec.fetch_id in _GROUP_LABEL_SHA256:
        pairs = pd.concat([raw.groups, raw.y], axis=1)
        csv = pairs.to_csv(index=False, header=False, lineterminator="\n")
        assert hashlib.sha256(csv.encode()).hexdigest() == _GROUP_LABEL_SHA256[spec.fetch_id]
    if spec.fetch_id == "eicu":
        assert set(raw.X.history_recorded) == set(raw.X.diagnosis_recorded) == {0, 1}
    elif spec.fetch_id == "kidney":
        assert pd.crosstab(raw.groups, raw.y).to_dict("index") == {
            "710+713": {0: 41, 1: 30},
            "711": {0: 25, 1: 14},
            "712+715": {0: 43, 1: 28},
            "714+716": {0: 44, 1: 25},
            "717": {0: 17, 1: 23},
        }
        assert {"1-Mar", "2-Mar", "ar", "abmrh", "tcmr", "row", "column", "well"}.isdisjoint(raw.X)
        np.testing.assert_allclose(
            np.expm1(raw.X.to_numpy(dtype=float)).sum(axis=1), 1e6, rtol=1e-6
        )
    elif spec.fetch_id == "preterm":
        assert pd.crosstab(raw.groups, raw.y).to_dict("index") == {
            "Sylhet": {0: 24, 1: 24},
            "Karachi": {0: 24, 1: 24},
            "Pemba": {0: 23, 1: 23},
            "Matlab": {0: 25, 1: 23},
            "Lusaka": {0: 22, 1: 19},
        }
        assert {"GA_AT_SAMPLE", "SAMPLE_TO_BIRTH", "Site", "ORIG_ID"}.isdisjoint(raw.X)
    elif spec.fetch_id == "metastasis":
        assert pd.crosstab(raw.groups, raw.y).to_dict("index") == {
            "VDX": {0: 229, 1: 105},
            "TRANSBIG": {0: 94, 1: 23},
            "MAINZ": {0: 154, 1: 28},
            "NKI": {0: 108, 1: 47},
            "UNT": {0: 86, 1: 21},
        }
        assert raw.X.columns.str.fullmatch(r"Entrez_[1-9][0-9]*").all()
        assert raw.X.isna().sum().sum() == 11998
        assert 0 < raw.X.min().min() <= raw.X.max().max() <= 1
    elif spec.fetch_id == "gains":
        assert raw.X.isna().mean().le(0.5).sum() == 183
    elif spec.fetch_id == "breast_pcr":
        assert pd.crosstab(raw.groups, raw.y).to_dict("index") == {
            "GSE16446": {0: 98, 1: 16},
            "GSE25066": {0: 324, 1: 85},
            "GSE32646": {0: 88, 1: 27},
            "GSE41998": {0: 178, 1: 67},
            "GSE66305": {0: 61, 1: 27},
        }
        assert raw.X.columns.str.fullmatch(r"Entrez_[1-9][0-9]*").all()
        ranks = raw.X.to_numpy()
        assert np.isfinite(ranks).all()
        # Accumulate all 12,502 float32 ranks in double precision.
        np.testing.assert_allclose(ranks.mean(axis=1, dtype=np.float64), (p + 1) / (2 * p))
    if spec.fetch_id in {"fibrosis", "pdac", "breast_pcr", "metastasis", "gbm"}:
        # A screen for near-identical tissue profiles, not an identity guarantee.
        between = raw.groups.to_numpy()[:, None] != raw.groups.to_numpy()
        assert np.corrcoef(raw.X.fillna(0).to_numpy())[between].max() < 0.99
    if spec.problem_type == "binary":
        assert raw.y.sum() == labels
    elif spec.problem_type == "multiclass":
        assert raw.y.value_counts().sort_index().tolist() == labels
    else:
        pairs = pd.concat([raw.groups, raw.y], axis=1)
        csv = pairs.to_csv(index=False, header=False, float_format="%.4f", lineterminator="\n")
        assert hashlib.sha256(csv.encode()).hexdigest() == labels
        if spec.fetch_id == "icc":
            assert raw.y.between(0, 18, inclusive="right").all() and raw.y.eq(18).sum() == 195
        elif spec.fetch_id == "gbm":
            assert raw.y.between(0, 24, inclusive="right").all() and raw.y.eq(24).sum() == 138
            assert raw.X.columns.str.fullmatch(r"ENSG\d+").all()
            assert raw.X.notna().all().all()
            assert raw.groups.value_counts().to_dict() == {
                "CGGA-325": 77,
                "CGGA-693": 123,
                "CPTAC": 135,
                "TCGA-Henry-Ford": 83,
                "TCGA-other": 84,
            }
        else:
            assert raw.y.between(np.log10(0.0137), 1).all()
            assert (np.isclose(raw.y, 1) | np.isclose(raw.y, np.log10(0.0137))).sum() == 62
            assert raw.X.columns.str.fullmatch(r"ENSG\d+").all()
            assert raw.X.notna().all().all()
            np.testing.assert_allclose(
                raw.X.to_numpy().mean(axis=1, dtype=np.float64), (p + 1) / (2 * p)
            )
    forbidden = {
        "hospitaladmitoffset",
        "hospitaladmitsource",
        "hospitalid",
        "patientunitstayid",
        "sample_id",
        "subject_id",
        "Subject ID",
        "Region",
        "Treatment",
        "raw file name",
        "plate",
        spec.target,
        spec.group_column,
    }
    assert forbidden.isdisjoint(raw.X.columns)
    dataset = bio_raw_to_dataset(raw, max_features=None)
    assert dataset.features.shape == (n, p)
    frame = dataset.to_dataframe()
    held = []
    for fold in range(5):
        bench = TabBenchBio(
            [name] if spec.is_classification else [],
            [] if spec.is_classification else [name],
            cv_folds=5,
            random_state=fold,
            train_subsample=100,
            bio_max_features=10000,
            cache_dir=root,
        )
        train, test = bench._split(frame, name, dataset)
        if not spec.is_classification:
            assert len(train) >= 200
        assert set(raw.groups.loc[train.index]).isdisjoint(raw.groups.loc[test.index])
        assert raw.groups.loc[test.index].nunique() == 1
        bench._training_groups[name] = raw.groups
        key = name + "_0"
        for budget in (20, 50, 100, 200, 500, 1000, None):
            bench.train_subsample = budget
            sample = bench._subsample_train(train[["target"]], key)
            assert len(sample) == min(budget or len(train), len(train))
            groups = bench.training_groups(key, sample)
            # Tuned models use seed 42. REALMLP and TABM use the fold index
            # and enlarge validation for small multiclass draws.
            fraction = (
                max(0.2, sample.target.nunique() / len(sample)) if spec.is_classification else 0.2
            )
            for seed in [0, 1, 2, 3, 4, 42]:
                split = {"validation_fraction": 0.2 if seed == 42 else fraction, "seed": seed}
                inner, valid = selection_split(sample, groups, split, spec.is_classification)
                assert min(len(inner), len(valid)) >= 2
                assert set(groups.iloc[inner]).isdisjoint(groups.iloc[valid])
        bench.train_subsample = 100
        train, test = bench._fit_apply_features(bench._subsample_train(train, key), test, key)
        assert train.columns.equals(test.columns) and 1 < len(train.columns) <= 10001
        assert len(train) == 100
        assert np.array_equal(test.target, raw.y.loc[test.index])
        held.extend(test.index)
    assert sorted(held) == list(range(n))
