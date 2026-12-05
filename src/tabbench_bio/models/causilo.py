"""Native estimator factory for Causilo 1.5."""

import numpy as np
from causilo import CausiloClassifier, CausiloRegressor

from tabbench_bio.models._tfm import torch_device


class _Causilo15Estimator:
    def __init__(self, task: str, *, fit_device: str, random_state: int) -> None:
        self.regression = task == "regression"
        estimator = CausiloRegressor if self.regression else CausiloClassifier
        self.model = estimator(
            device=fit_device,
            random_state=random_state,
            use_kv_cache=False,
            retain_preprocessing=True,
            model_version="1.5",
            max_context=None,
        )
        self.classes_: np.ndarray | None = None

    def fit(self, X, y):
        self.model.fit(X, y)
        if not self.regression:
            self.classes_ = np.asarray(self.model.classes_)
        return self

    def predict(self, X):
        if self.regression:
            return self.model.predict(X, output_type="mean")
        return self.model.predict(X)

    def predict_proba(self, X):
        assert not self.regression, "predict_proba is only available for classification"
        return self.model.predict_proba(X)


def create_causilo_15(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _Causilo15Estimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"CAUSILO-1.5 does not accept parameters: {sorted(params)}"
    fit_device = torch_device(device, num_cpus, "Causilo 1.5")
    return _Causilo15Estimator(task, fit_device=fit_device, random_state=random_state)
