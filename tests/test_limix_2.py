"""Native LimiX-2 adapter contracts and an opt-in smoke test using released weights."""

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("ldm_limix")

from ldm_limix.inference.v2_0.preprocess import (
    CategoricalFeatureEncoder,
    FilterValidFeatures,
    PolynomialInteractionGenerator,
)

from tabbench_bio.dataset import TaskType
from tabbench_bio.models import limix_2
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory
from tabbench_bio.models.limix_2 import _Predictor, create_limix_2


class _Backend:
    def __init__(self, **kwargs):
        self.settings = kwargs

    def predict(self, X, y, query, task_type):
        assert list(query.columns) == list(X.columns)
        if task_type == "Regression":
            return np.full(len(query), np.mean(y))
        self.classes, counts = np.unique(y, return_counts=True)
        return np.tile(counts / counts.sum(), (len(query), 1))


def _data(task_type):
    X = pd.DataFrame(np.random.default_rng(8).normal(size=(40, 6)), columns=list("abcdef"))
    y = pd.Series(np.arange(len(X)) % 3 if task_type == TaskType.Classification else X.a * 20 + 100)
    return X, y


@pytest.mark.parametrize("task_type", [TaskType.Classification, TaskType.Regression])
def test_adapter_contract(monkeypatch, task_type):
    downloads = []
    monkeypatch.setattr(limix_2, "_Predictor", _Backend)

    def download(**kwargs):
        downloads.append(kwargs)
        return "LimiX-2.ckpt"

    monkeypatch.setattr(limix_2, "hf_hub_download", download)
    X, y = _data(task_type)
    train = X.iloc[:32].copy()
    train["target"] = y.iloc[:32]
    model = EstimatorModel(create_limix_2, task_type, num_cpus=1, device="cpu")
    model.fit(train)
    query = X.iloc[32:]
    if task_type == TaskType.Classification:
        predictions = model.predict_proba(query)
        assert predictions.shape == (8, 3)
    else:
        predictions = model.predict(query)
        assert predictions.shape == (8,)
        np.testing.assert_allclose(predictions, y.iloc[:32].mean())
    assert np.isfinite(np.asarray(predictions)).all()
    assert downloads == [
        {
            "repo_id": "stable-ai/LimiX-2",
            "filename": "LimiX-2.ckpt",
            "revision": limix_2.CHECKPOINT_REVISION,
        }
    ]
    settings = model.estimator.model.settings
    assert settings["seed"] == 0
    assert settings["preprocess_num_jobs"] == 1
    assert settings["use_data_cache"] is False
    assert settings["cache_dir"].endswith("/limix-preprocess")
    assert settings["inference_with_DDP"] is False
    assert settings["inference_config"]["adaptive_svd"]["retry_on_cuda_resource_error"] is False


def test_filter_ignores_query_distribution():
    train = np.array([[1.0, 2.0, np.nan], [1.0, 3.0, np.nan]])
    query = np.array([[5.0, np.nan, 6.0]])
    filtered, _ = FilterValidFeatures().fit_transform(
        np.concatenate([train, query]), [], 0, y=np.array([0, 1])
    )
    np.testing.assert_allclose(filtered, [[2.0], [3.0], [np.nan]])


@pytest.mark.parametrize("strategy", ["ordinal_shuffled", "onehot"])
def test_encoder_fits_training_categories_only(strategy):
    train = np.array([[0.0, 1.0], [1.0, 2.0], [0.0, 3.0], [1.0, 4.0]])
    query = np.array([[7.0, 5.0], [0.0, 6.0]])
    encoder = CategoricalFeatureEncoder(encoding_strategy=strategy)
    values, _ = encoder.fit_transform(np.concatenate([train, query]), [0], 0, y=np.arange(4))
    transformer = encoder.transformer.transformers_[0][1]
    np.testing.assert_array_equal(transformer.categories_[0], [0.0, 1.0])
    if strategy == "ordinal_shuffled":
        assert np.isnan(values[4, 0])
        assert values[5, 0] == values[0, 0]
    assert np.isfinite(values[:, -1]).all()


def test_rejects_more_than_ten_classes_before_download(monkeypatch):
    monkeypatch.setattr(limix_2, "hf_hub_download", lambda **kw: pytest.fail("Downloaded weights"))
    frame = pd.DataFrame({"x": np.arange(44), "target": np.arange(44) % 11})
    model = EstimatorModel(create_limix_2, TaskType.Classification, num_cpus=1, device="cpu")
    with pytest.raises(ValueError, match="2-10 classes"):
        model.fit(frame)


def test_interaction_scaler_ignores_query_values():
    train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    step = PolynomialInteractionGenerator(max_interaction_features=2)
    step.fit_transform(np.vstack([train, [[1e6, 1e6]]]), [], 0, y=np.arange(3))
    np.testing.assert_allclose(step.feature_normalizer.mean_, train.mean(axis=0))


def test_regression_categories_are_fitted_on_training_only():
    predictor = object.__new__(_Predictor)
    frame = pd.DataFrame({"cat": ["a", "b", "a", "new"], "numeric": [1.0, 2.0, 3.0, 4.0]})
    values = predictor.convert_category2num(frame, train_rows=3)
    assert np.isnan(values[-1, 0])
    np.testing.assert_allclose(values[:3, 0], [0.0, 1.0, 0.0])


def test_gpu_request_fails_without_cuda(monkeypatch):
    monkeypatch.setattr(limix_2.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        create_limix_2(
            "classification", num_cpus=1, device="cuda", random_state=0, params={}, time_limit=None
        )


def test_registry_resolves_factory():
    assert estimator_factory("LIMIX-2") is create_limix_2


@pytest.mark.skipif(
    os.environ.get("TABBENCH_LIMIX_SMOKE") != "1", reason="Downloads LimiX-2 weights"
)
@pytest.mark.parametrize("task_type", [TaskType.Classification, TaskType.Regression])
def test_released_checkpoint(task_type):
    X, y = _data(task_type)
    X["category"] = pd.Series(["a", "b"] * 19 + ["a", "unseen"], dtype="category")
    train = X.iloc[:32].copy()
    train["target"] = y.iloc[:32]
    model = EstimatorModel(create_limix_2, task_type, num_cpus=4, device="cuda")
    model.fit(train)
    prediction = (
        model.predict_proba(X.iloc[32:])
        if task_type == TaskType.Classification
        else model.predict(X.iloc[32:])
    )
    assert np.isfinite(np.asarray(prediction)).all()
