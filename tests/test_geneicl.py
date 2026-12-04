"""Exercise GeneICL's bundled seed-0 weights and native factory on CPU."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("geneicl")

import torch
from geneicl import CKPT

from tabbench_bio.dataset import TaskType
from tabbench_bio.models import geneicl
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory
from tabbench_bio.models.geneicl import create_geneicl


def _data(classes=0):
    X = pd.DataFrame(np.random.default_rng(42).normal(5, 1, (44, 6)), columns=list("abcdef"))
    X["category"] = pd.Series(["a", "b"] * 20 + ["unseen", "b", "a", "unseen"], dtype="category")
    X.loc[2, "a"] = np.nan
    X.loc[41, "b"] = np.inf
    y = pd.Series(np.arange(40) % classes if classes else 100 + X.c.iloc[:40] * 20)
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
    X, y = _data(classes)
    train = X.iloc[:40].copy()
    train["target"] = y
    model = EstimatorModel(create_geneicl, task_type, num_cpus=1, device="cpu")
    model.fit(train)
    est = model.estimator
    categories = est._encoder._encoder.categories_[0].copy()
    support = est.model.X_.copy()
    if classes:
        prediction = model.predict_proba(X.iloc[40:])
        assert prediction.shape == (4, classes)
        np.testing.assert_allclose(prediction.sum(axis=1), 1, atol=1e-5)
    else:
        prediction = model.predict(X.iloc[40:])
        assert prediction.shape == (4,)
    assert np.isfinite(np.asarray(prediction)).all()
    np.testing.assert_array_equal(categories, ["a", "b"])
    np.testing.assert_array_equal(est._encoder._encoder.categories_[0], categories)
    np.testing.assert_array_equal(est.model.X_, support)
    assert est.model._runner.device == "cpu"
    assert est.model.ensemble_seed is None
    assert CKPT.name == "trm_segmented8_s0.pt"


@pytest.mark.parametrize(
    "task_type,classes", [(TaskType.Classification, 3), (TaskType.Regression, 0)]
)
def test_query_rows_do_not_change_other_predictions(task_type, classes):
    X, y = _data(classes)
    train = X.iloc[:40].copy()
    train["target"] = y
    model = EstimatorModel(create_geneicl, task_type, num_cpus=1, device="cpu")
    model.fit(train)
    fn = model.predict_proba if classes else model.predict
    first = np.asarray(fn(X.iloc[40:41]))
    query = X.iloc[40:].copy()
    query.loc[41:, list("abcdef")] = 1e6
    np.testing.assert_allclose(np.asarray(fn(query))[:1], first, rtol=1e-5, atol=1e-5)
    model.estimator.model._runner.query_chunk = 1
    np.testing.assert_allclose(np.asarray(fn(query))[:1], first, rtol=1e-5, atol=1e-5)


def test_more_than_ten_classes_fails_before_loading_weights(monkeypatch):
    monkeypatch.setattr(geneicl, "GeneICL", lambda **kw: pytest.fail("Loaded weights"))
    X, y = _data(11)
    train = X.iloc[:40].copy()
    train["target"] = y
    model = EstimatorModel(create_geneicl, TaskType.Classification, num_cpus=1, device="cpu")
    with pytest.raises(ValueError, match="2-10 classes"):
        model.fit(train)


def test_explicit_gpu_never_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        create_geneicl(
            "classification", num_cpus=1, device="cuda", random_state=0, params={}, time_limit=None
        )


def test_wrong_checkpoint_fails_before_loading_weights(monkeypatch):
    monkeypatch.setattr(geneicl, "CHECKPOINT_SHA256", "wrong-checkpoint")
    X, y = _data(0)
    train = X.iloc[:40].copy()
    train["target"] = y
    model = EstimatorModel(create_geneicl, TaskType.Regression, num_cpus=1, device="cpu")
    with pytest.raises(AssertionError, match="seed-0 checkpoint"):
        model.fit(train)


def test_registry_resolves_factory():
    assert estimator_factory("GENEICL") is create_geneicl
