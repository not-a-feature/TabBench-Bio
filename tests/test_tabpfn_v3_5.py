import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor

from tabbench_bio.dataset import TaskType
from tabbench_bio.model_registry import MODEL_REGISTRY
from tabbench_bio.models import tabpfn_v3_5
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory
from tabbench_bio.models.tabpfn_v3_5 import _estimator, create_tabpfn_v3_5


@pytest.mark.parametrize(
    "task,n_classes", [("classification", 2), ("classification", 12), ("regression", 0)]
)
def test_native_fit_and_predict_contract(monkeypatch, task, n_classes):
    monkeypatch.setitem(sys.modules, "tabpfn", ModuleType("tabpfn"))
    if n_classes > 10:
        pytest.importorskip("tabpfn_extensions")
    backend = DummyClassifier(strategy="prior") if n_classes else DummyRegressor()
    monkeypatch.setattr(tabpfn_v3_5, "_estimator", lambda *args: backend)
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(48, 4)), columns=["a", "b", "c", "d"])
    X["target"] = np.arange(48) % n_classes if n_classes else np.arange(48, dtype=float)
    task_type = TaskType.Classification if n_classes else TaskType.Regression
    model = EstimatorModel(create_tabpfn_v3_5, task_type, num_cpus=1, device="cpu")
    model.fit(X)
    assert model.predict(X.iloc[:4]).shape == (4,)
    if n_classes:
        assert np.isfinite(model.predict_proba(X.iloc[:4])).all().all()


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_v35_factory_selects_explicit_version_and_settings(monkeypatch, task):
    calls = []

    class Classifier:
        @classmethod
        def create_default_for_version(cls, version, **kwargs):
            calls.append((cls, version, kwargs))
            return cls()

    class Regressor(Classifier):
        pass

    class Versions:
        V3_5 = "v3.5"

    tabpfn = ModuleType("tabpfn")
    tabpfn.TabPFNClassifier = Classifier
    tabpfn.TabPFNRegressor = Regressor
    constants = ModuleType("tabpfn.constants")
    constants.ModelVersion = Versions
    monkeypatch.setitem(sys.modules, "tabpfn", tabpfn)
    monkeypatch.setitem(sys.modules, "tabpfn.constants", constants)

    _estimator(task, "cuda:0", [2])

    assert calls == [
        (
            Regressor if task == "regression" else Classifier,
            "v3.5",
            {
                "device": "cuda:0",
                "n_estimators": 8,
                "categorical_features_indices": [2],
                "ignore_pretraining_limits": True,
                "random_state": 0,
            },
        )
    ]


def test_v35_has_expected_registry_entry():
    assert estimator_factory("TABPFN-V3.5") is create_tabpfn_v3_5
    assert MODEL_REGISTRY["TABPFN-V3.5"].max_features == 20_000


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_v35_checkpoint_survives_sklearn_cloning(task):
    pytest.importorskip("tabpfn")
    from tabpfn.constants import ModelVersion

    if "V3_5" not in ModelVersion.__members__:
        pytest.skip("Requires the tabpfn35 extra (TabPFN 10.3.0)")
    model = clone(_estimator(task, "cpu", None))
    assert Path(model.model_path).name == "tabpfn-v3.5-20260909.safetensors"
    assert model.n_estimators == 8
    assert model.random_state == 0


def test_gpu_request_cannot_fall_back_to_cpu(monkeypatch):
    import torch

    monkeypatch.setitem(sys.modules, "tabpfn", ModuleType("tabpfn"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        create_tabpfn_v3_5(
            "classification",
            num_cpus=1,
            device="cuda",
            random_state=0,
            params={},
            time_limit=None,
        )


def test_v35_roster_and_reference_config_agree():
    root = Path(__file__).resolve().parents[1]
    from tabbench_bio.model_registry import model_entry

    roster = [
        model_entry(entry) for entry in json.loads((root / "configs/models/all.json").read_text())
    ]
    model = next(row for row in roster if row["key"] == "TABPFN-V3.5")
    reference = json.loads((root / "configs/grid_tabpfn_v3_5.json").read_text())
    assert model == {"key": "TABPFN-V3.5", "device": "gpu", "environment": "tabpfn35"}
    assert (
        next(row for row in roster if row["key"] == "TABPFN-WIDE-5K-NE3")["environment"]
        != model["environment"]
    )
    assert reference["models"] == [model]
    assert reference["caps"] == [10_000]
    assert reference["samples"] == [100]
