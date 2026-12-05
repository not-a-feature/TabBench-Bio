"""Exercise the real Causilo 1.5 backend with tiny, local test weights on CPU."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("causilo.v1_5.nn.model")

import torch

from tabbench_bio.dataset import TaskType
from tabbench_bio.models.causilo import create_causilo_15
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory


def test_explicit_gpu_never_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        create_causilo_15(
            "classification", num_cpus=1, device="cuda", random_state=0, params={}, time_limit=None
        )


def test_registry_resolves_factory():
    assert estimator_factory("CAUSILO-1.5") is create_causilo_15


@pytest.mark.parametrize(
    ("task_type", "task", "max_classes", "prediction_shape"),
    [
        (TaskType.Classification, "classification", 10, (4, 2)),
        (TaskType.Regression, "regression", 0, (4,)),
    ],
)
def test_causilo_15_fits_all_training_rows(
    tmp_path, monkeypatch, task_type, task, max_classes, prediction_shape
):
    from causilo.model_selection import RUNTIME15_FORMAT
    from causilo.v1_5 import checkpoints as runtime_checkpoints
    from causilo.v1_5.nn import model as runtime_model
    from safetensors.torch import save_file

    config = runtime_model.ModelConfig(
        max_classes=max_classes, width=16, column_depth=1, prediction_depth=1
    )
    config_bytes = json.dumps(
        {
            "architecture": RUNTIME15_FORMAT,
            "format_version": 1,
            "config_version": 1,
            "task": task,
            "model": config.to_dict(),
        }
    ).encode("utf-8")
    (tmp_path / "config.json").write_bytes(config_bytes)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        weights = runtime_model.Model(config).state_dict()
    save_file(
        weights,
        tmp_path / "model.safetensors",
        metadata={
            "architecture": RUNTIME15_FORMAT,
            "format_version": "1",
            "task": task,
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        },
    )
    monkeypatch.setattr(runtime_checkpoints, "download_checkpoint", lambda source: tmp_path)

    rng = np.random.default_rng(42)
    features = pd.DataFrame(rng.normal(size=(104, 3)), columns=list("abc"))
    train = features.iloc[:100].copy()
    train["target"] = np.arange(100) % 2 if max_classes else rng.normal(size=100)
    test = features.iloc[100:]
    model = EstimatorModel(create_causilo_15, task_type, num_cpus=1, device="cpu")
    model.fit(train)
    predictions = model.predict_proba(test) if max_classes else model.predict(test)
    assert predictions.shape == prediction_shape
    assert np.isfinite(np.asarray(predictions)).all()
