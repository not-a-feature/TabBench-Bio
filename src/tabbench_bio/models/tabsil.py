"""Native estimator factory for TabSil 1.5 (aiden-jeon/tabsil-1-5)."""

from importlib.metadata import version

import numpy as np
from tabsil import TabSilClassifier, TabSilRegressor

from tabbench_bio.models._tfm import torch_device

CHECKPOINT_REF = "aiden-jeon/tabsil-1-5@3b2e0fcaa29b50d1f88cc751e733d3418b14fd65"


class _TabSilEstimator:
    def __init__(self, task: str, *, fit_device: str, random_state: int) -> None:
        self.regression = task == "regression"
        self.fit_device = fit_device
        self.random_state = random_state
        self.model = None
        self.classes_: np.ndarray | None = None

    def prepare(self) -> None:
        if self.model is not None:
            return
        estimator = TabSilRegressor if self.regression else TabSilClassifier
        self.model = estimator(
            CHECKPOINT_REF,
            device=self.fit_device,
            random_state=self.random_state,
        )

    def fit(self, X, y):
        self.prepare()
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


def create_tabsil_1_5(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _TabSilEstimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"TABSIL-1.5 does not accept parameters: {sorted(params)}"
    if version("tabsil") != "0.2.3":
        raise RuntimeError("TABSIL-1.5 requires tabsil==0.2.3; install the tabsil profile.")
    fit_device = torch_device(device, num_cpus, "TabSil")
    return _TabSilEstimator(task, fit_device=fit_device, random_state=random_state)
