"""TabOmics native factory integration with small local weights."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("tabomics")

import torch
from tabomics import Classifier
from tabomics.model import TabOmicsConfig
from tabomics.model import TabOmicsModel as Backend

from tabbench_bio.dataset import TaskType
from tabbench_bio.model_registry import MODEL_REGISTRY
from tabbench_bio.models import tabomics
from tabbench_bio.models.estimator import EstimatorModel, estimator_factory
from tabbench_bio.models.tabomics import create_tabomics


@pytest.mark.parametrize("classes,features", [(2, 6), (3, 513)])
def test_predictions_and_query_independence(monkeypatch, classes, features):
    with torch.random.fork_rng():
        torch.manual_seed(42)
        backend = Backend(
            TabOmicsConfig(
                embedding_size=16, num_attention_heads=2, mlp_hidden_size=32, num_layers=2
            )
        )

    def classifier(model, device, n_estimators):
        assert model == "v2.5"
        return Classifier(model=backend, device=device, n_estimators=n_estimators)

    monkeypatch.setattr(tabomics, "Classifier", classifier)
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(28, features))).add_prefix("f")
    X["category"] = pd.Series(["a", "b"] * 12 + ["new"] * 4, dtype="category")
    X.loc[2, "f0"] = np.nan
    train = X.iloc[:24].copy()
    train["target"] = np.arange(24) % classes
    model = EstimatorModel(
        create_tabomics,
        TaskType.Classification,
        num_cpus=1,
        device="cpu",
        params={"n_estimators": 1},
    )
    model.fit(train)
    prediction = model.predict_proba(X.iloc[24:])
    assert prediction.shape == (4, classes)
    assert model.estimator.model.n_features_in_ == features + 1
    assert np.isfinite(prediction.to_numpy()).all()
    np.testing.assert_allclose(model.predict_proba(X.iloc[24:25]), prediction.iloc[:1], atol=1e-6)
    assert model.estimator.model.preprocessor_.transform(X.iloc[24:]).shape[1] == features + 1


def test_registration_and_limits():
    spec = MODEL_REGISTRY["TABOMICS-8E"]
    assert spec.supported_tasks == ("classification",)
    assert spec.max_classes == 10
    assert spec.max_features is None
    assert estimator_factory("TABOMICS-8E") is create_tabomics
    assert dict(spec.hyperparameters) == {"n_estimators": 8}
