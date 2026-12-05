"""Native estimator factory for the released LightPFN 1.5.1 estimators."""

from importlib.metadata import version

import numpy as np
from lightpfn import LightPFNClassifier, LightPFNRegressor

from tabbench_bio.models._tfm import torch_device

CHECKPOINT_REVISION = "00a2536cfd76dbac121e63b1da99b580c2be67c3"


class _LightPFNEstimator:
    def __init__(self, task: str, *, fit_device: str, num_cpus: int, random_state: int) -> None:
        self.regression = task == "regression"
        self.fit_device = fit_device
        self.num_cpus = num_cpus
        self.random_state = random_state
        self.model = None
        self.classes_: np.ndarray | None = None

    def prepare(self) -> None:
        if self.model is not None:
            return
        estimator = LightPFNRegressor if self.regression else LightPFNClassifier
        self.model = estimator(
            device=self.fit_device,
            n_threads=self.num_cpus,
            random_state=self.random_state,
            repo_id="ueuegio/LightPFN",
            revision=CHECKPOINT_REVISION,
        )

    def fit(self, X, y):
        if not self.regression:
            classes = np.unique(y)
            if not 2 <= len(classes) <= 10:
                raise ValueError("LightPFN supports 2-10 classes.")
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


def create_lightpfn(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _LightPFNEstimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"LIGHTPFN does not accept parameters: {sorted(params)}"
    if version("lightpfn") != "1.5.1":
        raise RuntimeError("LIGHTPFN requires lightpfn==1.5.1; install the lightpfn profile.")
    fit_device = torch_device(device, num_cpus, "LightPFN")
    return _LightPFNEstimator(
        task, fit_device=fit_device, num_cpus=num_cpus, random_state=random_state
    )
