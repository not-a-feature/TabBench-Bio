"""Native estimator factory for the standard TabPFN-3.5 checkpoint."""

from importlib import import_module

import numpy as np

from tabbench_bio.models._tfm import CategoricalEncoder, torch_device, wrap_many_class


def _estimator(
    task: str,
    device: str,
    categorical_features_indices: list[int] | None,
    random_state: int = 0,
):
    tabpfn = import_module("tabpfn")
    model_version = import_module("tabpfn.constants").ModelVersion
    estimator = tabpfn.TabPFNRegressor if task == "regression" else tabpfn.TabPFNClassifier
    return estimator.create_default_for_version(
        model_version.V3_5,
        device=device,
        n_estimators=8,
        categorical_features_indices=categorical_features_indices,
        ignore_pretraining_limits=True,
        random_state=random_state,
    )


class _TabPFNV35Estimator:
    def __init__(self, task: str, *, fit_device: str, random_state: int) -> None:
        self.task = task
        self.regression = task == "regression"
        self.fit_device = fit_device
        self.random_state = random_state
        self._encoder = CategoricalEncoder()
        self.model = None
        self.classes_: np.ndarray | None = None

    def fit(self, X, y):
        X_enc = self._encoder.fit_transform(X)
        cat_indices = self._encoder.cat_indices_ or None
        model = _estimator(self.task, self.fit_device, cat_indices, self.random_state)
        if not self.regression:
            model = wrap_many_class(
                model, len(np.unique(y)), max_classes=10, random_state=self.random_state
            )
        model.fit(X_enc, y)
        self.model = model
        if not self.regression:
            self.classes_ = np.asarray(self.model.classes_)
        return self

    def predict(self, X):
        assert self.model is not None
        return self.model.predict(self._encoder.transform(X))

    def predict_proba(self, X):
        assert not self.regression and self.model is not None
        return self.model.predict_proba(self._encoder.transform(X))


def create_tabpfn_v3_5(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _TabPFNV35Estimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"TABPFN-V3.5 does not accept parameters: {sorted(params)}"
    import_module("tabpfn")
    fit_device = torch_device(device, num_cpus, "TabPFN-3.5")
    return _TabPFNV35Estimator(task, fit_device=fit_device, random_state=random_state)
