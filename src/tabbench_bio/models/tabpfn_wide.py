"""Native estimator factory for TabPFN-Wide (wide-dataset TabPFN variant)."""

from importlib import import_module

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from tabbench_bio.models._tfm import CategoricalEncoder, torch_device, wrap_many_class

_REQUIRED_PARAMS = frozenset({"model_name", "n_estimators"})
_ALLOWED_PARAMS = frozenset({"model_name", "n_estimators", "features_per_group"})


class _CloneableTabPFNWide(BaseEstimator, ClassifierMixin):
    """Clone-safe wrapper that builds ``TabPFNWideClassifier`` lazily in ``fit`` for ECOC."""

    def __init__(
        self,
        model_name: str,
        device: str = "cuda:0",
        n_estimators: int = 3,
        features_per_group: int = 1,
        categorical_features_indices: list[int] | None = None,
        ignore_pretraining_limits: bool = True,
        random_state: int = 0,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.n_estimators = n_estimators
        self.features_per_group = features_per_group
        self.categorical_features_indices = categorical_features_indices
        self.ignore_pretraining_limits = ignore_pretraining_limits
        self.random_state = random_state

    def fit(self, X, y):
        wide_clf = import_module("tabpfnwide.classifier").TabPFNWideClassifier
        self.model_ = wide_clf(
            model_name=self.model_name,
            device=self.device,
            n_estimators=self.n_estimators,
            features_per_group=self.features_per_group,
            categorical_features_indices=self.categorical_features_indices,
            ignore_pretraining_limits=self.ignore_pretraining_limits,
            random_state=self.random_state,
        )
        self.model_.fit(X, y)
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def to(self, device):
        self.model_.to(device)
        self.device = str(device)
        return self


class _TabPFNWideEstimator:
    def __init__(
        self,
        *,
        fit_device: str,
        model_name: str,
        n_estimators: int,
        features_per_group: int,
        random_state: int,
    ) -> None:
        self.fit_device = fit_device
        self.model_name = model_name
        self.n_estimators = n_estimators
        self.features_per_group = features_per_group
        self.random_state = random_state
        self._encoder = CategoricalEncoder()
        self.model = None
        self.classes_: np.ndarray | None = None

    def fit(self, X, y):
        X_enc = self._encoder.fit_transform(X)
        cat_indices = self._encoder.cat_indices_ or None
        base = _CloneableTabPFNWide(
            model_name=self.model_name,
            device=self.fit_device,
            n_estimators=self.n_estimators,
            features_per_group=self.features_per_group,
            categorical_features_indices=cat_indices,
            ignore_pretraining_limits=True,
            random_state=self.random_state,
        )
        self.model = wrap_many_class(
            base, len(np.unique(y)), max_classes=10, random_state=self.random_state
        )
        self.model.fit(X_enc, y)
        self.classes_ = np.asarray(self.model.classes_)
        return self

    def predict(self, X):
        assert self.model is not None
        return self.model.predict(self._encoder.transform(X))

    def predict_proba(self, X):
        assert self.model is not None
        return self.model.predict_proba(self._encoder.transform(X))


def create_tabpfn_wide(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _TabPFNWideEstimator:
    assert task == "classification", f"TabPFN-Wide supports classification only, got {task}"
    unknown = set(params) - _ALLOWED_PARAMS
    assert not unknown, f"Unsupported TABPFN-WIDE parameter(s): {sorted(unknown)}"
    missing = _REQUIRED_PARAMS - set(params)
    assert not missing, f"Missing required TABPFN-WIDE parameter(s): {sorted(missing)}"
    import_module("tabpfnwide")
    fit_device = torch_device(device, num_cpus, "TabPFN-Wide")
    features_per_group = params["features_per_group"] if "features_per_group" in params else 1
    return _TabPFNWideEstimator(
        fit_device=fit_device,
        model_name=params["model_name"],
        n_estimators=params["n_estimators"],
        features_per_group=features_per_group,
        random_state=random_state,
    )
