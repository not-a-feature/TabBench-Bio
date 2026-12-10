"""Exercise the pinned LightPFN weights through the native factory on CPU."""

from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("lightpfn")

import torch

from tabbench_bio.dataset import TaskType
from tabbench_bio.models import lightpfn
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory
from tabbench_bio.models.lightpfn import CHECKPOINT_REVISION, create_lightpfn


def _data(classes=0, features=6):
    X = pd.DataFrame(
        np.random.default_rng(42).normal(size=(44, features)),
        columns=[f"x{i}" for i in range(features)],
    )
    X["kind"] = ["a", "b"] * 20 + ["unseen", "b", "a", "unseen"]
    X["integer_category"] = np.arange(44) % 3
    X.loc[2, "x0"] = np.nan
    y = pd.Series(np.arange(40) % classes if classes else 100 + X.x1.iloc[:40] * 20)
    return X, y


@pytest.mark.parametrize(
    "task_type,classes",
    [
        (TaskType.Classification, 2),
        (TaskType.Classification, 3),
        (TaskType.Classification, 10),
        (TaskType.Regression, 0),
    ],
)
def test_released_checkpoint_fit_and_predict(task_type, classes):
    assert version("lightpfn") == "1.5.1"
    X, y = _data(classes)
    train = X.iloc[:40].copy()
    train["target"] = y
    model = EstimatorModel(create_lightpfn, task_type, num_cpus=1, device="cpu")
    model.fit(train)
    est = model.estimator.model
    assert est.device == "cpu"
    assert est.n_threads == 1
    assert est.revision == CHECKPOINT_REVISION
    assert est.n_estimators == (4 if classes else 2)
    assert est.max_context == (20_000 if classes else 50_000)
    if classes:
        prediction = model.predict_proba(X.iloc[40:])
        assert prediction.shape == (4, classes)
        np.testing.assert_allclose(prediction.sum(axis=1), 1, atol=1e-5)
    else:
        prediction = model.predict(X.iloc[40:])
        assert prediction.shape == (4,)
    assert np.isfinite(np.asarray(prediction)).all()


def test_class_limit_fails_before_loading_weights(monkeypatch):
    monkeypatch.setattr(lightpfn, "LightPFNClassifier", lambda **kw: pytest.fail("Loaded weights"))
    X, y = _data(11)
    train = X.iloc[:40].copy()
    train["target"] = y
    model = EstimatorModel(create_lightpfn, TaskType.Classification, num_cpus=1, device="cpu")
    with pytest.raises(ValueError, match="2-10 classes"):
        model.fit(train)


def test_explicit_gpu_never_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        create_lightpfn(
            "classification", num_cpus=1, device="cuda", random_state=0, params={}, time_limit=None
        )


def test_wrong_package_version_fails_before_loading_weights(monkeypatch):
    monkeypatch.setattr(lightpfn, "version", lambda package: "1.5.0")
    with pytest.raises(RuntimeError, match="lightpfn==1.5.1"):
        create_lightpfn(
            "classification", num_cpus=1, device="cpu", random_state=0, params={}, time_limit=None
        )


def test_registry_resolves_factory():
    assert estimator_factory("LIGHTPFN") is create_lightpfn
