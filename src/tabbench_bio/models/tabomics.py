"""Native estimator factory for the released TabOmics v2.5 classifier."""

import numpy as np
from tabomics import Classifier

from tabbench_bio.models._tfm import torch_device

_REQUIRED_PARAMS = frozenset({"n_estimators"})


class _TabOmicsEstimator:
    def __init__(self, *, fit_device: str, n_estimators: int) -> None:
        self.fit_device = fit_device
        self.n_estimators = n_estimators
        self.model: Classifier | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X, y):
        classes = np.unique(y)
        assert 2 <= len(classes) <= 10, "TabOmics supports 2-10 classes."
        self.model = Classifier(
            model="v2.5", device=self.fit_device, n_estimators=self.n_estimators
        ).fit(X, y)
        self.classes_ = np.asarray(self.model.classes_)
        return self

    def predict(self, X):
        assert self.model is not None
        return self.model.predict(X)

    def predict_proba(self, X):
        assert self.model is not None
        return self.model.predict_proba(X)


def create_tabomics(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _TabOmicsEstimator:
    assert task == "classification", f"TabOmics supports classification only, got {task}"
    assert set(params) == _REQUIRED_PARAMS, (
        f"TABOMICS requires exactly {sorted(_REQUIRED_PARAMS)}, got {sorted(params)}"
    )
    fit_device = torch_device(device, num_cpus, "TabOmics")
    n_estimators = params["n_estimators"]
    assert isinstance(n_estimators, int) and n_estimators >= 1
    return _TabOmicsEstimator(fit_device=fit_device, n_estimators=n_estimators)
