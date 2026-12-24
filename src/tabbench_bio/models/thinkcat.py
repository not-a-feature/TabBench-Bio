"""Native estimator factory for Thinkcat-Small (Thinkcat-Labs/Thinkcat)."""

from importlib.metadata import version

import numpy as np
from thinkcat import ThinkcatClassifier, ThinkcatRegressor

from tabbench_bio.models._tfm import torch_device

HUB_REPO = "Thinkcat-Labs/Thinkcat"
HUB_REVISION = "4c3453c7486e9428a4e7a8ab4f9db71c59a2a890"


class _ThinkcatSmallEstimator:
    def __init__(self, task: str, *, fit_device: str, random_state: int) -> None:
        self.regression = task == "regression"
        self.fit_device = fit_device
        self.random_state = random_state
        self.model = None
        self.classes_: np.ndarray | None = None

    def prepare(self) -> None:
        if self.model is not None:
            return
        estimator = ThinkcatRegressor if self.regression else ThinkcatClassifier
        self.model = estimator(
            size="small",
            mode="default",
            repo_id=HUB_REPO,
            revision=HUB_REVISION,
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


def create_thinkcat_small(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _ThinkcatSmallEstimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"THINKCAT-SMALL does not accept parameters: {sorted(params)}"
    if version("thinkcat") != "1.0.2":
        raise RuntimeError("THINKCAT-SMALL requires thinkcat==1.0.2; install the thinkcat profile.")
    fit_device = torch_device(device, num_cpus, "Thinkcat-Small")
    return _ThinkcatSmallEstimator(task, fit_device=fit_device, random_state=random_state)
