"""Verify the EXAONE adapter without CUDA or checkpoint downloads."""

import sys
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from tabbench_bio.dataset import TaskType
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory, verify_estimator

KEY = "EXAONE-TABULAR-1.5"


@pytest.fixture
def backend(monkeypatch):
    package = ModuleType("exaonetabular")
    package.__version__ = "1.5.0"
    package.EXAONETabularClassifier = Mock()
    package.EXAONETabularRegressor = Mock()
    tfm = ModuleType("tabbench_bio.models._tfm")
    tfm.torch_device = Mock(return_value="cuda:0")
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, tfm.__name__, tfm)
    module = "tabbench_bio.models.exaone_tabular"
    monkeypatch.delitem(sys.modules, module, raising=False)
    yield package, tfm
    sys.modules.pop(module, None)


@pytest.mark.parametrize("classes", [2, 14, 0])
def test_base_preset_and_wide_input(backend, classes):
    package, tfm = backend
    if classes:
        task = TaskType.Classification
        load = package.EXAONETabularClassifier.from_pretrained
        digest = "c99ca987325408e6723c004b808772861b804fe68ab74b356eb1959b365305ea"
        load.return_value.classes_ = np.arange(classes)
        load.return_value.predict_proba.return_value = np.full((2, classes), 1 / classes)
    else:
        task = TaskType.Regression
        load = package.EXAONETabularRegressor.from_pretrained
        digest = "cd15ab02de48ec26d33ba4ed50b970b01f95dd7ad3c90f755a093dc0ef7f7834"
        load.return_value.predict.return_value = np.array([4.5, 6.5])

    frame = pd.DataFrame(np.random.default_rng(42).normal(size=(30, 513))).add_prefix("f")
    frame.iloc[0, 0] = np.nan
    train = frame.iloc[:28].copy()
    train["target"] = [f"c{i % classes}" for i in range(28)] if classes else np.arange(28)
    test = frame.iloc[28:]
    model = EstimatorModel(estimator_factory(KEY), task, num_cpus=4, device="cuda", random_state=3)
    model.fit(train)
    tfm.torch_device.assert_called_once_with("cuda", 4, "EXAONE Tabular 1.5")
    load.assert_called_once_with(
        weights="hf://LG-AI-Research/EXAONE-Tabular",
        revision="cc9242c2aaec27ebe0aea5cf6016260bd4e976a3",
        expected_digest=digest,
        device="cuda:0",
        seed=3,
        preset="base",
        ensemble_count=32,
        n_groups=2,
        adaptive_ensemble=False,
        column_cap=500,
    )
    pd.testing.assert_frame_equal(load.return_value.fit.call_args.args[0], frame.iloc[:28])
    if classes:
        proba = model.predict_proba(test)
        assert list(proba.columns) == sorted(set(train["target"]))
        assert proba.index.equals(test.index)
        pd.testing.assert_frame_equal(load.return_value.predict_proba.call_args.args[0], test)
    else:
        pd.testing.assert_series_equal(
            model.predict(test), pd.Series([4.5, 6.5], index=test.index, name="target")
        )


def test_reject_cpu_preset_overrides_and_wrong_runtime(backend):
    package, _ = backend
    factory = estimator_factory(KEY)
    with pytest.raises(RuntimeError, match="CUDA"):
        EstimatorModel(factory, TaskType.Regression, device="cpu")
    with pytest.raises(AssertionError, match="preset"):
        EstimatorModel(factory, TaskType.Classification, device="cuda", params={"preset": "fast"})
    package.__version__ = "1.0.0"
    with pytest.raises(RuntimeError, match="exaone15"):
        verify_estimator(KEY)
    package.EXAONETabularClassifier.from_pretrained.assert_not_called()
    package.EXAONETabularRegressor.from_pretrained.assert_not_called()
