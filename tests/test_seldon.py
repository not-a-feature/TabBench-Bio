"""Exercise both Seldon adapters with the real backend and small local checkpoints."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("neuralk_oss")

import torch
from neuralk_oss import Seldon, SeldonRegressor
from neuralk_oss.model import seldon as backend
from neuralk_oss.model.config import SeldonConfig

from tabbench_bio.dataset import TaskType
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory
from tabbench_bio.models.seldon import (
    CHECKPOINT_REVISIONS,
    REGRESSION_CHECKPOINT_REVISIONS,
    _FullFeatureRecipe,
    create_seldon,
    create_seldon_mini,
)


@pytest.fixture
def local_weights(tmp_path, monkeypatch):
    config = SeldonConfig(
        embed_dim=8,
        use_rmsnorm=True,
        head={"task": "classification", "max_classes": 10},
        col={"num_blocks": 1, "nhead": 2, "bias_free_ln": True},
        row={"num_blocks": 1, "nhead": 2, "num_cls": 2, "bias_free_ln": True},
        icl={"num_blocks": 1, "nhead": 2, "bias_free_ln": True},
        num_inducing_points=4,
        num_frequencies=4,
        icl_channels=16,
        num_icl_key_value_heads_for_query=None,
    )
    for task, head in (
        ("classification", {"task": "classification", "max_classes": 10}),
        ("regression", {"task": "regression", "num_quantiles": 7}),
    ):
        settings = config.model_copy(
            update={"head": type(config).model_validate({**config.model_dump(), "head": head}).head}
        )
        with torch.random.fork_rng():
            torch.manual_seed(42)
            Seldon(settings).save_pretrained(tmp_path / task)

    resolve_checkpoint = backend.resolve_checkpoint

    def resolve(name_or_path, *, task=None, revision=None, **kwargs):
        name = (
            str(name_or_path).split("/")[-1].removesuffix("-classifier").removesuffix("-regressor")
        )
        revisions = (
            REGRESSION_CHECKPOINT_REVISIONS if task == "regression" else CHECKPOINT_REVISIONS
        )
        assert revision == revisions[name]
        return resolve_checkpoint(tmp_path / task, task=task)

    monkeypatch.setattr(backend, "resolve_checkpoint", resolve)


@pytest.mark.parametrize("factory,members", [(create_seldon, 8), (create_seldon_mini, 4)])
@pytest.mark.parametrize("classes", [2, 3, 12])
def test_predict_and_query_independence(local_weights, factory, members, classes):
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(28, 4)), columns=list("abcd"))
    X["category"] = pd.Series(["a", "b"] * 12 + ["unseen", "b", "a", "b"], dtype="category")
    X.loc[2, "a"] = np.nan
    train = X.iloc[:24].copy()
    train["target"] = np.arange(24) % classes
    model = EstimatorModel(factory, TaskType.Classification, num_cpus=1, device="cpu")
    model.fit(train)
    assert model.estimator.model.n_estimators == members
    assert model.estimator.model.estimator.recipe.half_shuffle is True
    assert not model.estimator.model._subsampled
    prediction = model.predict_proba(X.iloc[24:])
    assert prediction.shape == (4, classes)
    assert np.isfinite(prediction.to_numpy()).all()
    np.testing.assert_allclose(prediction.sum(axis=1), 1, atol=1e-5)
    np.testing.assert_allclose(model.predict_proba(X.iloc[24:25]), prediction.iloc[:1], atol=1e-5)


@pytest.mark.parametrize("factory", [create_seldon, create_seldon_mini])
def test_all_features_reach_the_network(local_weights, monkeypatch, factory):
    widths = []
    original = Seldon.encode_context

    def record(self, X, *args, **kwargs):
        widths.append(X.shape[-1])
        return original(self, X, *args, **kwargs)

    monkeypatch.setattr(Seldon, "encode_context", record)
    X = pd.DataFrame(np.random.default_rng(5).normal(size=(14, 513))).add_prefix("f")
    train = X.iloc[:12].copy()
    train["target"] = [0, 1] * 6
    model = EstimatorModel(factory, TaskType.Classification, num_cpus=1, device="cpu")
    model.fit(train)
    assert np.isfinite(model.predict_proba(X.iloc[12:]).to_numpy()).all()
    assert widths and set(widths) == {513}


@pytest.mark.parametrize("factory", [create_seldon, create_seldon_mini])
def test_gpu_request_requires_cuda(monkeypatch, factory):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        factory(
            "classification", num_cpus=1, device="cuda", random_state=0, params={}, time_limit=None
        )


def test_both_models_resolve_together():
    assert estimator_factory("SELDON") is create_seldon
    assert estimator_factory("SELDON-MINI") is create_seldon_mini


@pytest.mark.parametrize(
    "factory,ckpt", [(create_seldon, "seldon"), (create_seldon_mini, "seldon-mini")]
)
@pytest.mark.parametrize("budget", [0, 4096, 2**30])
def test_regression_matches_released_cache(local_weights, factory, ckpt, budget):
    torch.set_num_threads(1)
    X = pd.DataFrame(np.random.default_rng(12).normal(size=(32, 6))).add_prefix("f")
    X["category"] = pd.Categorical(["a", "b"] * 16)
    X.iloc[2, 0] = np.nan
    y = pd.Series(np.linspace(-3, 5, 28) + np.random.default_rng(4).normal(size=28))
    y_scaled = (y - y.mean()) / y.std()
    reference = SeldonRegressor.from_pretrained(
        ckpt,
        revision=REGRESSION_CHECKPOINT_REVISIONS[ckpt],
        device="cpu",
        estimator_batch_size=1,
        query_chunk_size=16,
        max_cache_gb=budget / 2**30,
    )
    recipe = reference.estimator.recipe
    reference.estimator.recipe = _FullFeatureRecipe(**vars(recipe))
    train = X.iloc[:28].copy()
    train["target"] = y
    model = EstimatorModel(factory, TaskType.Regression, num_cpus=1, device="cpu")
    model.fit(train)
    model.estimator.model.estimator.cache_budget = budget
    reference.fit(X.iloc[:28], y_scaled)
    expected = reference.predict(X.iloc[28:]) * y.std() + y.mean()
    actual = model.predict(X.iloc[28:]).to_numpy()
    assert actual.shape == (4,) and np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    assert model.estimator.model.estimator._encoded_bytes <= budget


@pytest.mark.parametrize("version", [1, 2])
def test_cgroup_headroom_uses_tightest_ancestor(monkeypatch, version):
    from pathlib import Path

    from tabbench_bio.models.seldon_cache import _headroom

    if version == 1:
        records = "10:memory:/job/step\n0::/system.slice/slurmd.service"
        root = "/sys/fs/cgroup/memory"
        limit, usage = "memory.limit_in_bytes", "memory.usage_in_bytes"
        unlimited = str(2**63 - 4096)
    else:
        records = "0::/job/step"
        root = "/sys/fs/cgroup"
        limit, usage = "memory.max", "memory.current"
        unlimited = "max"
    files = {
        "/proc/self/cgroup": records,
        f"{root}/job/step/{limit}": "200",
        f"{root}/job/step/{usage}": "50",
        f"{root}/job/{limit}": "160",
        f"{root}/job/{usage}": "140",
        f"{root}/{limit}": unlimited,
    }
    monkeypatch.setattr(Path, "read_text", lambda p: files[str(p).replace("\\", "/")])
    monkeypatch.setattr(Path, "is_file", lambda p: str(p).replace("\\", "/") in files)
    assert _headroom() == 20
