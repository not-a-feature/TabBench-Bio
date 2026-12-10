"""Native estimator factory for LightPFN 2 (lightpfn==2.0.1)."""

from importlib.metadata import version

import numpy as np
from lightpfn import LightPFNClassifier, LightPFNRegressor

from tabbench_bio.models._tfm import torch_device

CHECKPOINT_REVISION = "3801e7d082e7c48353f2ae3a5a05ac466dace4ae"


class _LightPFN2Estimator:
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
            max_features=None,
            repo_id="ueuegio/LightPFN",
            revision=CHECKPOINT_REVISION,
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


def create_lightpfn_2(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _LightPFN2Estimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"LIGHTPFN-2 does not accept parameters: {sorted(params)}"
    if version("lightpfn") != "2.0.1":
        raise RuntimeError("LIGHTPFN-2 requires lightpfn==2.0.1; install the lightpfn2 profile.")
    fit_device = torch_device(device, num_cpus, "LightPFN 2")
    return _LightPFN2Estimator(
        task, fit_device=fit_device, num_cpus=num_cpus, random_state=random_state
    )
