"""Exercise the real Kumo backend using small, local test checkpoints."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("sdm")

import sdm
import torch
from sdm.models.kumo.tabular.model import MODEL_KWARGS

from tabbench_bio.dataset import TaskType
from tabbench_bio.models import kumo_tabular
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory
from tabbench_bio.models.kumo_tabular import (
    CHECKPOINT_REVISION,
    create_kumo_large,
    create_kumo_medium,
)


@pytest.fixture(params=[("medium", create_kumo_medium), ("large", create_kumo_large)])
def local_weights(tmp_path, monkeypatch, request):
    size, factory = request.param
    config = {
        **MODEL_KWARGS[size],
        "cell_channels": 8,
        "num_embedding_layers": 1,
        "num_embedding_heads": 2,
        "num_inducing_points": 4,
        "num_frequencies": 4,
        "icl_channels": 32,
        "num_icl_layers": 1,
        "num_icl_heads": 2,
    }
    monkeypatch.setitem(MODEL_KWARGS, size, config)
    for task, filename in [("classification", "classifier"), ("regression", "regressor")]:
        with torch.random.fork_rng():
            torch.manual_seed(12)
            model = sdm.models.KumoTabular(task=task, size=size, pretrained=False)
            for parameter in model.parameters():
                if not parameter.any():
                    torch.nn.init.normal_(parameter, std=0.02)
        torch.save(model.models[task].state_dict(), tmp_path / f"{filename}.pt")

    def download(repo_id, filename, revision):
        assert repo_id == "nvidia/Kumo-Tabular"
        assert revision == CHECKPOINT_REVISION
        assert filename.startswith(f"{size}/")
        return str(tmp_path / filename.split("/")[1])

    monkeypatch.setattr(kumo_tabular, "hf_hub_download", download)
    return factory


@pytest.mark.parametrize(
    "task_type,classes",
    [(TaskType.Classification, 2), (TaskType.Classification, 12), (TaskType.Regression, 0)],
)
def test_fit_predict_and_unseen_categories(local_weights, task_type, classes):
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(28, 4)), columns=list("abcd"))
    X["category"] = pd.Series(["a", "b"] * 12 + ["unseen", "b", "a", "b"], dtype="category")
    X.loc[2, "a"] = np.nan
    train = X.iloc[:24].copy()
    train["target"] = np.arange(24) % classes if classes else 100 + X.b.iloc[:24] * 20
    model = EstimatorModel(local_weights, task_type, num_cpus=1, device="cpu")
    model.fit(train)
    assert model.estimator.model._cache is None
    assert len(model.estimator._contexts) == 8
    assert all(context.x.device.type == "cpu" for context in model.estimator._contexts)
    if classes:
        prediction = model.predict_proba(X.iloc[24:])
        assert prediction.shape == (4, classes)
        np.testing.assert_allclose(prediction.sum(axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(
            model.predict_proba(X.iloc[24:25]), prediction.iloc[:1], atol=1e-5
        )
    else:
        prediction = model.predict(X.iloc[24:])
        assert prediction.shape == (4,)
        np.testing.assert_allclose(model.predict(X.iloc[24:25]), prediction.iloc[:1], atol=1e-5)
    assert np.isfinite(np.asarray(prediction)).all()


def test_more_than_500_features_reach_the_network(local_weights, monkeypatch):
    from sdm.models.kumo.tabular.row_embedding import RowEmbedding

    widths = []
    original = RowEmbedding.forward

    def record(self, x, *args, **kwargs):
        widths.append(x.shape[-1])
        return original(self, x, *args, **kwargs)

    monkeypatch.setattr(RowEmbedding, "forward", record)
    X = pd.DataFrame(np.random.default_rng(5).normal(size=(14, 513))).add_prefix("f")
    train = X.iloc[:12].copy()
    train["target"] = [0, 1] * 6
    model = EstimatorModel(local_weights, TaskType.Classification, num_cpus=1, device="cpu")
    model.fit(train)
    assert np.isfinite(model.predict_proba(X.iloc[12:]).to_numpy()).all()
    assert widths and set(widths) == {513}


def test_explicit_gpu_never_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        create_kumo_medium(
            "classification", num_cpus=1, device="cuda", random_state=0, params={}, time_limit=None
        )


@pytest.mark.parametrize(
    "key,factory",
    [("KUMO-TABULAR-MEDIUM", create_kumo_medium), ("KUMO-TABULAR-LARGE", create_kumo_large)],
)
def test_registry_and_foundation_model_category(key, factory):
    from tabbench_bio import dashboard, site

    assert estimator_factory(key) is factory
    assert dashboard.MODEL_CATEGORY[key] == site.MODEL_CATEGORY[key] == "Tabular Foundation"
