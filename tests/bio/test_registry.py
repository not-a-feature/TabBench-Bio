"""Unit tests for the configurable bio dataset registry (network-free)."""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest

from tabbench_bio.bio import datasets as ds
from tabbench_bio.bio.datasets import BioDatasetSpec, load_specs


def test_bundled_registry_loads_and_validates():
    specs = load_specs()  # the bundled data/bio_datasets.json
    assert specs, "registry is empty"
    # bio_id uniqueness is enforced by load_specs; spot-check a known entry.
    assert "OpenML-1138" in specs
    assert specs["OpenML-1138"].source == "openml"


def test_active_datasets_have_public_descriptions():
    for spec in load_specs().values():
        if spec.enabled:
            assert spec.description and len(spec.description.split()) >= 20, spec.bio_id


def test_dataset_source_links_are_overviews_separate_from_downloads():
    from tabbench_bio.dashboard import dataset_source_url

    for spec in load_specs().values():
        if spec.enabled:
            source = spec.source_url or dataset_source_url(spec.source, spec.fetch_id)
            assert source and source.startswith("https://"), spec.bio_id
            assert source != spec.download_url, spec.bio_id
            assert "/api/access/datafile/" not in source, spec.bio_id
            assert not source.endswith((".csv", ".csv.gz", ".parquet", ".zip")), spec.bio_id


def test_curated_datasets_enabled_and_safe_sources_present():
    runnable = ds.runnable_specs()
    by_source = {s.source for s in runnable}
    assert {
        "openml",
        "tcga",
        "geo",
        "geo_matrix",
        "fusionai",
        "local",
        "mgnify",
        "metagenomics",
        "tdc",
        "gp",
        "chembl",
    } <= by_source
    assert all(s.is_curated for s in runnable)


def test_problem_type_filtering():
    assert "OpenML-1138" in ds.bio_dataset_names("binary")
    assert "GEO-GSE10893" in ds.bio_dataset_names("multiclass")
    assert "OpenML-1138" not in ds.bio_dataset_names("multiclass")


@pytest.mark.parametrize(
    "name,target,labels",
    [
        ("MGYS00001056", "isolation source", ["oral", "gut", "vaginal"]),
        ("MGYS00005379", "environment (material)", ["ss", "sw", "cut"]),
        ("MGYS00005380", "isolation source", ["oral", "gut"]),
    ],
)
def test_mgnify_registry_matches_retained_labels(name, target, labels):
    spec = load_specs()[name]
    assert spec.target == target
    assert spec.problem_type == ("binary" if len(labels) == 2 else "multiclass")
    spec.validate_target(pd.Series(labels))


@pytest.mark.parametrize(
    "kind,values,issue",
    [
        ("binary", [0, 1, 2], "found 3"),
        ("binary", [1, None], "found 1"),
        ("multiclass", ["a", "b", None], "found 2"),
        ("regression", ["1", "two"], "finite numeric"),
        ("regression", [1, float("inf")], "finite numeric"),
        ("regression", [None], "finite numeric"),
    ],
)
def test_registry_rejects_inconsistent_targets(kind, values, issue):
    spec = BioDatasetSpec("toy", "local", "x.csv", target="y", problem_type=kind)
    with pytest.raises(ValueError, match=f"toy: {kind}.*{issue}"):
        spec.validate_target(pd.Series(values))


def test_target_check_counts_only_observed_labels_and_preserves_numeric_regression():
    spec = BioDatasetSpec("toy", "local", "x.csv", target="y", problem_type="binary")
    labels = pd.Series(pd.Categorical(["a", "b", None], categories=["a", "b", "unused"]))
    spec.validate_target(labels)
    with pytest.raises(ValueError, match="found 2"):
        replace(spec, problem_type="multiclass").validate_target(labels)
    replace(spec, problem_type="regression").validate_target(pd.Series([1, 2, 3, 3, None]))


@pytest.mark.parametrize(
    "dataset",
    [
        "TCGA-TCGA-BRCA_Gene-Expression-Quantification",
        "TCGA-TCGA-HNSC_Gene-Expression-Quantification",
        "MGYS00005285",
        "MGYS00005380",
        "Clinical-RCC-OS24m",
    ],
)
def test_retired_endpoint_is_listed_but_not_runnable(dataset):
    assert not ds.get_spec(dataset).enabled
    assert dataset not in ds.bio_dataset_names()


def test_brca_embedding_requires_group_identifiers():
    assert ds.get_spec("local-BRCA_Evo2-VEP").group_column == "group_id"


def test_protein_embeddings_are_enabled_grouped_and_pinned_for_download():
    specs = load_specs()
    expected = {
        "local-DeepLoc2-Fungi-ESM2": ("binary", "homology_partition"),
        "local-PEER-BetaLactamase-ESM2": ("regression", "mutation_position"),
    }
    for name, (problem_type, group_column) in expected.items():
        spec = specs[name]
        assert spec.enabled
        assert spec.data_type == "Protein Embedding"
        assert spec.problem_type == problem_type
        assert spec.group_column == group_column
        assert spec.embedding_column is None
        assert spec.redistributable
        assert spec.download_url.endswith("/" + spec.fetch_id)
        assert len(spec.download_sha256) == 64


def test_new_embedding_arcene_and_methylation_panels_are_curated():
    specs = load_specs()
    fusion = specs["FusionAI-NTv2-GeneFusion"]
    assert fusion.source == "fusionai"
    assert fusion.fetch_id == "18713246/nt-middle"
    assert fusion.data_type == "DNA Embedding"
    assert fusion.problem_type == "binary"
    assert fusion.redistributable

    arcene = specs["OpenML-1458"]
    assert arcene.fetch_id == "1458"
    assert arcene.target == "Class"
    assert arcene.data_type == "Mass Spectrometry"

    smoking = specs["GEO-GSE50660-Methylation-Smoking"]
    schizophrenia = specs["GEO-GSE147221-Methylation-Schizophrenia"]
    assert smoking.problem_type == "multiclass"
    assert schizophrenia.problem_type == "binary"
    assert schizophrenia.group_column == "geo_title_plate"
    assert all(spec.source_max_features == 30_000 for spec in (smoking, schizophrenia))


def test_tdc_endpoints_are_grouped_and_not_marked_for_rehosting():
    specs = load_specs()
    tdc = [spec for spec in specs.values() if spec.source == "tdc" and spec.enabled]
    assert len(tdc) == 6
    assert all(spec.target == "Y" for spec in tdc)
    assert all(not spec.redistributable for spec in tdc)
    assert all(spec.download_url and spec.download_sha256 and spec.citation for spec in tdc)


def test_genomic_prediction_panels_are_the_four_curated_regressions():
    specs = load_specs()
    gp = {spec.bio_id: spec for spec in specs.values() if spec.source == "gp" and spec.enabled}
    assert set(gp) == {
        "gp-maize-FT",
        "gp-rice-FT",
        "gp-soy-YLD",
        "gp-switchgrass-HT",
    }
    assert all(spec.problem_type == "regression" for spec in gp.values())
    assert all(spec.redistributable for spec in gp.values())
    for spec in gp.values():
        assert set(spec.download_files) == {
            f"{spec.fetch_id}_geno.csv",
            f"{spec.fetch_id}_pheno.csv",
        }
        assert spec.source_url and spec.citation


@pytest.mark.parametrize(
    "asset",
    [
        {"url": "http://example.org/file", "checksum": "0" * 32, "algorithm": "md5"},
        {"url": "https://example.org/file", "checksum": "bad", "algorithm": "md5"},
        {"url": "https://example.org/file", "checksum": "0" * 32, "algorithm": "sha256"},
        {"url": "https://example.org/file", "checksum": "0" * 32, "algorithm": "unknown"},
        {"url": "https://example.org/file", "checksum": "0" * 32},
    ],
)
def test_multifile_registry_rejects_invalid_source_identity(asset):
    spec = ds.get_spec("gp-maize-FT")
    with pytest.raises(AssertionError):
        replace(spec, download_files={"maize_geno.csv": asset})


@pytest.mark.parametrize("filename", ["", ".", "..", "../escape.csv"])
def test_multifile_registry_rejects_invalid_cache_filename(filename):
    spec = ds.get_spec("gp-maize-FT")
    with pytest.raises(AssertionError, match="plain filenames"):
        replace(spec, download_files={filename: spec.download_files["maize_geno.csv"]})


def test_multifile_registry_rejects_conflicting_download_configuration():
    spec = ds.get_spec("gp-maize-FT")
    with pytest.raises(AssertionError, match="either download_files or download_url"):
        replace(spec, download_url="https://example.org/file", download_sha256="0" * 64)


def test_chembl_endpoints_are_curated_regressions_not_marked_for_rehosting():
    specs = load_specs()
    chembl = [spec for spec in specs.values() if spec.source == "chembl" and spec.enabled]
    assert {spec.bio_id for spec in chembl} == {"CHEMBL206", "CHEMBL2034"}
    assert all(spec.target == "pchembl_value" for spec in chembl)
    assert all(spec.problem_type == "regression" for spec in chembl)
    assert all(not spec.redistributable for spec in chembl)


def test_unknown_field_rejected(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"bio_id": "x", "source": "openml", "fetch_id": "1", "bogus": 1}]))
    with pytest.raises(ValueError, match="unknown field"):
        load_specs(bad)


def test_tox21_and_st001000_have_explicit_targets_and_source_policies():
    specs = load_specs()
    for endpoint in ("SR-MMP", "NR-AhR"):
        spec = specs[f"MoleculeNet-Tox21-{endpoint}"]
        assert spec.enabled and spec.source == "moleculenet"
        assert spec.fetch_id == spec.target == endpoint
        assert spec.problem_type == "binary" and not spec.redistributable
        assert spec.download_url.endswith("/tox21.csv.gz") and len(spec.download_sha256) == 64
    st = specs["MW-ST001000-CD-UC"]
    assert st.enabled and st.source == "metabolomics"
    assert st.target == "diagnosis" and st.license == "CC BY 4.0"
    assert st.data_type == "Metabolomics"
    assert "DF=ST001000_AN001880_res.txt" in st.download_url
    assert len(st.download_sha256) == 64


def test_unknown_source_rejected():
    with pytest.raises(ValueError, match="unknown source"):
        BioDatasetSpec(bio_id="x", source="nope", fetch_id="1")


def test_resolved_eval_metric_defaults_by_problem_type():
    spec = BioDatasetSpec(
        bio_id="x", source="openml", fetch_id="1", target="t", problem_type="binary"
    )
    assert spec.resolved_eval_metric() == "roc_auc"
