"""Released FTFM backend with small local weights; no network or GPU required."""

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("ftfm")

import torch
from ftfm import FTFM, FTFMConfig
from safetensors.torch import save_file

from tabbench_bio.dataset import TaskType
from tabbench_bio.models import ftfm
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory
from tabbench_bio.models.ftfm import CHECKPOINT_REVISION, create_ftfm


@pytest.fixture
def local_weights(tmp_path, monkeypatch):
    config = FTFMConfig(
        dim=16,
        num_heads=2,
        num_layers=2,
        label_add=True,
        block_ffn=2,
        latent_ffn=2,
        equivariant_head=True,
    )
    with torch.random.fork_rng():
        torch.manual_seed(42)
        model = FTFM(config).eval()
    save_file(
        {k: v.clone().contiguous() for k, v in model.state_dict().items()},
        str(tmp_path / "model.safetensors"),
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model": asdict(config),
                "checkpoint_had_ema": True,
                "weight_selection": "weight_ema",
            }
        )
    )

    def download(repo_id, revision, allow_patterns):
        assert repo_id == "josifgrabocka/ftfm"
        assert revision == CHECKPOINT_REVISION
        assert allow_patterns == ["config.json", "model.safetensors"]
        return str(tmp_path)

    monkeypatch.setattr(ftfm, "snapshot_download", download)


@pytest.mark.parametrize("classes", [2, 3, 12])
def test_predict_and_query_independence(local_weights, classes):
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(28, 5))).add_prefix("f")
    X["category"] = pd.Series(["a", "b"] * 12 + ["new"] * 4, dtype="category")
    X.loc[2, "f0"] = np.nan
    train = X.iloc[:24].copy()
    train["target"] = np.arange(24) % classes
    model = EstimatorModel(create_ftfm, TaskType.Classification, num_cpus=1, device="cpu")
    model.fit(train)
    assert model.estimator.n_estimators == 8
    assert model.estimator.view_batch_size == 1
    assert model.estimator.random_state == 42
    actual = model.predict_proba(X.iloc[24:])
    assert actual.shape == (4, classes)
    assert np.isfinite(actual.to_numpy()).all()
    np.testing.assert_allclose(model.predict_proba(X.iloc[24:25]), actual.iloc[:1], atol=1e-6)


def test_no_adapter_feature_cap(local_weights):
    X = pd.DataFrame(np.random.default_rng(5).normal(size=(14, 513))).add_prefix("f")
    train = X.iloc[:12].copy()
    train["target"] = [0, 1] * 6
    model = EstimatorModel(create_ftfm, TaskType.Classification, num_cpus=1, device="cpu")
    model.fit(train)
    assert model.estimator.n_features_in_ == 513
    assert np.isfinite(model.predict_proba(X.iloc[12:]).to_numpy()).all()


def test_explicit_gpu_requires_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        create_ftfm(
            "classification", num_cpus=1, device="cuda", random_state=0, params={}, time_limit=None
        )


def test_registration_and_full_grid():
    from tabbench_bio.predictions import CLASSIFICATION_ONLY_MODELS
    from tabbench_bio.resources import resource_root

    assert estimator_factory("FTFM") is create_ftfm
    assert "FTFM" in CLASSIFICATION_ONLY_MODELS
    grid = json.loads((resource_root() / "configs/grid_sweep_all.json").read_text())
    roster = json.loads((resource_root() / "configs/models/all.json").read_text())
    assert any(row["key"] == "FTFM" for row in roster)
    assert "FTFM" not in grid["model_cells"]
