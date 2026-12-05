"""Native estimator factories for Seldon and Seldon-Mini."""

import numpy as np
import sdm.processing as sp
from neuralk_oss import SeldonClassifier, SeldonRecipe, SeldonRegressor

from tabbench_bio.models._tfm import torch_device

CHECKPOINT_REVISIONS = {
    "seldon": "54479903c8863a22789a9bc7a71dea7bb43dcb06",
    "seldon-mini": "9a7e0cbbe4b42dd49a3a99ef954467a9c789d722",
}
REGRESSION_CHECKPOINT_REVISIONS = {
    "seldon": "290b8e3e6f3d5748c02d2414742cc4b4f9ac01d3",
    "seldon-mini": "67d1672fa193a82d9bf5a3b8f921fa5c9587c280",
}


class _FullFeatureRecipe(SeldonRecipe):
    def features(self):
        return [step for step in super().features() if not isinstance(step, sp.SelectColumns)]


class _SeldonEstimator:
    def __init__(self, task: str, *, checkpoint: str, fit_device: str, random_state: int) -> None:
        self.regression = task == "regression"
        self.checkpoint = checkpoint
        self.fit_device = fit_device
        self.random_state = random_state
        self.model = None
        self._max_context_size = 0
        self.classes_: np.ndarray | None = None

    def prepare(self, *, max_context_size: int = 200_000) -> None:
        if self.model is not None and self._max_context_size >= max_context_size:
            return
        options = {
            "device": self.fit_device,
            "random_state": self.random_state,
            "max_context_size": max_context_size,
            "query_chunk_size": 16,
            "estimator_batch_size": 1,
            "max_cache_gb": 32.0,
        }
        if self.regression:
            self.model = SeldonRegressor.from_pretrained(
                self.checkpoint,
                revision=REGRESSION_CHECKPOINT_REVISIONS[self.checkpoint],
                **options,
            )
        else:
            # Preserve the original classification weights and packaged recipe.
            self.model = SeldonClassifier.from_config(
                self.checkpoint,
                checkpoint=f"Neuralk-AI/{self.checkpoint}",
                revision=CHECKPOINT_REVISIONS[self.checkpoint],
                **options,
            )
        recipe = self.model.estimator.recipe
        self.model.estimator.recipe = _FullFeatureRecipe(**vars(recipe))
        self._max_context_size = max_context_size

    def fit(self, X, y):
        self.prepare(max_context_size=max(200_000, len(X)))
        assert self.model is not None
        self.model.fit(X, y)
        if not self.regression:
            self.classes_ = np.asarray(self.model.classes_)
        return self

    def predict(self, X):
        assert self.model is not None
        return self.model.predict(X)

    def predict_proba(self, X):
        assert not self.regression and self.model is not None
        return self.model.predict_proba(X)


def create_seldon(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _SeldonEstimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"SELDON does not accept parameters: {sorted(params)}"
    fit_device = torch_device(device, num_cpus, "Seldon")
    return _SeldonEstimator(
        task, checkpoint="seldon", fit_device=fit_device, random_state=random_state
    )


def create_seldon_mini(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _SeldonEstimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"SELDON-MINI does not accept parameters: {sorted(params)}"
    fit_device = torch_device(device, num_cpus, "Seldon-Mini")
    return _SeldonEstimator(
        task, checkpoint="seldon-mini", fit_device=fit_device, random_state=random_state
    )
