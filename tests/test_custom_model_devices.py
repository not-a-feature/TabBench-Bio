import pytest

pytest.importorskip("torch")

from tabbench_bio.model_registry import MODEL_REGISTRY
from tabbench_bio.models.estimator import estimator_factory
from tabbench_bio.models.tabpfn_wide import _CloneableTabPFNWide, create_tabpfn_wide
from tabbench_bio.predictions import CLASSIFICATION_ONLY_MODELS


class _TabPFNWideEstimator:
    def to(self, device):
        self.device = str(device)


def test_tabpfn_wide_cloneable_moves_its_estimator():
    model = _CloneableTabPFNWide(model_name="wide-v2-5k", device="cuda:0")
    model.model_ = _TabPFNWideEstimator()

    assert model.to("cpu") is model
    assert model.device == "cpu"
    assert model.model_.device == "cpu"


def test_tabpfn_wide_5k_ne3_resolves_the_regular_5k_checkpoint():
    spec = MODEL_REGISTRY["TABPFN-WIDE-5K-NE3"]
    assert estimator_factory("TABPFN-WIDE-5K-NE3") is create_tabpfn_wide
    assert dict(spec.hyperparameters) == {"model_name": "wide-v2-5k", "n_estimators": 3}
    assert "TABPFN-WIDE-5K-NE3" in CLASSIFICATION_ONLY_MODELS
