from argparse import Namespace
from copy import deepcopy

import pytest

from tabbench_bio.bio.datasets import get_spec, resolve_dataset_names
from tabbench_bio.cli import _apply_run_filters


def _args(**overrides):
    values = {
        "model": None,
        "include_model": [],
        "exclude_model": [],
        "include_data_type": [],
        "include_dataset": [],
        "exclude_data_type": [],
    }
    values.update(overrides)
    return Namespace(**values)


def _config():
    return {
        "models": ["GBM", "MITRA", "TABFM", "TABPFN-V3"],
        "datasets_classification": ["OpenML-1138", "OpenML-1458"],
        "datasets_regression": ["OpenML-46983", "OpenML-430"],
    }


@pytest.mark.parametrize("prefix", ["datasets", "dataset_names"])
def test_null_dataset_lists_expand_before_filters(prefix):
    config = {"models": ["RF"], f"{prefix}_classification": None, f"{prefix}_regression": None}
    _apply_run_filters(config, _args(include_dataset=["OpenML-1138", "OpenML-46983"]))
    assert config[f"{prefix}_classification"] == ["OpenML-1138"]
    assert config[f"{prefix}_regression"] == ["OpenML-46983"]


def test_empty_dataset_lists_stay_empty():
    config = {"models": ["RF"], "datasets_classification": [], "datasets_regression": []}
    _apply_run_filters(config, _args())
    assert config["datasets_classification"] == config["datasets_regression"] == []


def test_clinical_filter_is_an_overlapping_slice_across_tasks():
    config = {"models": ["RF"], "datasets_classification": None, "datasets_regression": None}
    other = deepcopy(config)
    _apply_run_filters(config, _args(include_data_type=["Clinical"]))
    _apply_run_filters(other, _args(exclude_data_type=["Clinical"]))
    assert len(config["datasets_classification"]) == 9
    assert "Clinical-Preterm-Birth" in config["datasets_classification"]
    assert "Clinical-RCC-OS24m" not in config["datasets_classification"]
    assert set(config["datasets_regression"]) == {
        "Clinical-ICC-OS18m",
        "AML-Cytarabine",
        "Clinical-GBM-OS24m",
    }
    for task in ("classification", "regression"):
        key = f"datasets_{task}"
        assert set(config[key]).isdisjoint(other[key])
        assert other[key] == [
            name for name in resolve_dataset_names(None, task) if not get_spec(name).clinical
        ]
    _apply_run_filters(config, _args(include_data_type=["Gene Expression"]))
    assert set(config["datasets_classification"]) == {
        "Clinical-PDAC-OS1y",
        "Clinical-NAFLD-Fibrosis",
        "Clinical-Breast-pCR",
        "Clinical-Breast-DM5y",
        "Clinical-Kidney-Rejection",
    }
    assert config["datasets_regression"] == ["AML-Cytarabine", "Clinical-GBM-OS24m"]


def test_curated_data_type_filter_does_not_expand_to_dashboard_aliases():
    config = {
        "models": ["RF"],
        "datasets_classification": ["TDC-BBB-Martins"],
        "datasets_regression": ["OpenML-430", "TDC-AqSolDB"],
    }
    _apply_run_filters(config, _args(include_data_type=["Molecular properties"]))
    assert config["datasets_classification"] == []
    assert config["datasets_regression"] == ["OpenML-430"]


def test_dataset_filter_preserves_models_and_excludes_other_datasets():
    config = _config()
    _apply_run_filters(config, _args(include_dataset=["OpenML-1138"]))
    assert config["datasets_classification"] == ["OpenML-1138"]
    assert config["datasets_regression"] == []
    assert config["models"] == _config()["models"]


def test_gene_expression_phase_filters_only_the_dataset_modality():
    config = _config()

    _apply_run_filters(config, _args(include_data_type=["Gene Expression"]))

    assert config == {
        "models": ["GBM", "MITRA", "TABFM", "TABPFN-V3"],
        "datasets_classification": ["OpenML-1138"],
        "datasets_regression": ["OpenML-46983"],
    }


def test_gene_expression_phase_filters_loaded_runtime_dataset_names():
    config = {
        **_config(),
        "dataset_names_classification": ["OpenML-1138", "OpenML-1458"],
        "dataset_names_regression": ["OpenML-46983", "OpenML-430"],
    }

    _apply_run_filters(config, _args(include_data_type=["Gene Expression"]))

    assert config["datasets_classification"] == ["OpenML-1138", "OpenML-1458"]
    assert config["datasets_regression"] == ["OpenML-46983", "OpenML-430"]
    assert config["dataset_names_classification"] == ["OpenML-1138"]
    assert config["dataset_names_regression"] == ["OpenML-46983"]


def test_regular_then_deferred_model_phases_partition_remaining_units():
    regular = _config()
    deferred = deepcopy(regular)

    _apply_run_filters(
        regular,
        _args(
            exclude_model=["MITRA", "TABFM", "TABPFN-V3"],
            exclude_data_type=["Gene Expression"],
        ),
    )
    _apply_run_filters(
        deferred,
        _args(
            include_model=["MITRA", "TABFM", "TABPFN-V3"],
            exclude_data_type=["Gene Expression"],
        ),
    )

    assert regular == {
        "models": ["GBM"],
        "datasets_classification": ["OpenML-1458"],
        "datasets_regression": ["OpenML-430"],
    }
    assert deferred == {
        "models": ["MITRA", "TABFM", "TABPFN-V3"],
        "datasets_classification": ["OpenML-1458"],
        "datasets_regression": ["OpenML-430"],
    }
