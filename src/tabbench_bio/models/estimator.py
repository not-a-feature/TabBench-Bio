"""Uniform execution wrapper for native peer estimators."""

import inspect
import os
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from tabbench_bio.dataset import TaskType
from tabbench_bio.model_registry import MODEL_REGISTRY, canonical_model_key


def resolve_num_cpus() -> int:
    """Resolve the model thread budget from the environment or host CPU count."""
    if "TABBENCH_MODEL_CPUS" in os.environ:
        num_cpus = int(os.environ["TABBENCH_MODEL_CPUS"])
    elif "SLURM_CPUS_PER_TASK" in os.environ:
        num_cpus = int(os.environ["SLURM_CPUS_PER_TASK"])
    else:
        count = os.cpu_count()
        assert count is not None and count >= 1, "Cannot determine CPU count"
        num_cpus = count
    assert num_cpus >= 1, f"num_cpus must be >= 1, got {num_cpus}"
    return num_cpus


def estimator_factory(key: str):
    """Resolve a registered model key to its native estimator factory, or None for AUTOGLUON."""
    canonical = canonical_model_key(key)
    assert canonical in MODEL_REGISTRY, f"Unknown model: {key}"
    spec = MODEL_REGISTRY[canonical]
    if spec.estimator is None:
        return None
    module, factory_name = spec.estimator.split(":")
    factory = vars(import_module(module))[factory_name]
    assert callable(factory), f"Estimator factory is not callable: {spec.estimator}"
    return factory


def verify_estimator(key: str) -> None:
    """Verify that a registered model's factory and required backend packages import cleanly."""
    canonical = canonical_model_key(key)
    assert canonical in MODEL_REGISTRY, f"Unknown model: {key}"
    if canonical == "AUTOGLUON":
        assert import_module("tabbench_bio.model").AutoGluonModel is not None
    else:
        factory = estimator_factory(canonical)
        assert factory is not None, f"No estimator factory for {canonical}"
    for package in MODEL_REGISTRY[canonical].required_packages:
        import_module(package)


class EstimatorModel:
    """Single uniform runner for every native peer model.

    Handles classification label encoding, regression target standardization,
    explicit execution context forwarding, group propagation, and strict
    prediction validation.
    """

    def __init__(
        self,
        factory,
        task_type: TaskType,
        *,
        num_cpus: int | None = None,
        device: str = "cpu",
        random_state: int = 0,
        params: dict | None = None,
        time_limit: float | None = None,
    ) -> None:
        assert task_type in (TaskType.Classification, TaskType.Regression), (
            f"Unsupported task type: {task_type}"
        )
        assert device in ("cpu", "cuda"), f"Invalid device: {device!r}"
        resolved_cpus = resolve_num_cpus() if num_cpus is None else num_cpus
        assert resolved_cpus >= 1, f"num_cpus must be >= 1, got {resolved_cpus}"
        assert time_limit is None or time_limit > 0, f"time_limit must be > 0, got {time_limit}"

        self.task_type = task_type
        self.classification = task_type == TaskType.Classification
        self.num_cpus = resolved_cpus
        self.device = device
        self.random_state = random_state
        self.params = dict(params) if params is not None else {}
        self.time_limit = time_limit

        task = "classification" if self.classification else "regression"
        self.estimator = factory(
            task,
            num_cpus=self.num_cpus,
            device=self.device,
            random_state=self.random_state,
            params=dict(self.params),
            time_limit=self.time_limit,
        )
        self._label_encoder: LabelEncoder | None = None
        self._class_order: np.ndarray | None = None
        self._classes: np.ndarray | None = None
        self._target_mean: float | None = None
        self._target_std: float | None = None
        self._feature_columns: list | None = None

    def fit(self, data_train: pd.DataFrame, *, groups: pd.Series | None = None) -> "EstimatorModel":
        assert data_train.columns.is_unique, "Duplicate columns in training data"
        assert "target" in data_train.columns, "Training frame must contain a 'target' column"
        assert len(data_train) > 0, "Cannot fit on an empty training frame"
        if groups is not None:
            assert groups.index.equals(data_train.index), "Training groups are misaligned"
            assert not groups.isna().any(), "Missing biological training groups"

        X = data_train.drop(columns="target")
        self._feature_columns = list(X.columns)

        accepts_groups = "groups" in inspect.signature(self.estimator.fit).parameters

        if self.classification:
            target = data_train["target"]
            assert not target.isna().any(), "Missing classification targets in training split"
            if pd.api.types.is_numeric_dtype(target):
                assert np.isfinite(target.to_numpy(dtype=float)).all(), (
                    "Non-finite numeric classification targets in training split"
                )
            self._label_encoder = LabelEncoder()
            encoded = self._label_encoder.fit_transform(target)
            n_classes = len(self._label_encoder.classes_)
            assert n_classes >= 2, f"{n_classes} class(es) in the training split; cannot fit."
            y_fit = pd.Series(encoded, index=data_train.index, name="target")
        else:
            values = data_train["target"].to_numpy(dtype=float)
            assert np.isfinite(values).all(), "Non-finite regression targets in training split"
            if accepts_groups:
                # Estimators with internal validation split (e.g., PyTabKit) standardize
                # targets strictly on their inner training partition to avoid validation leakage.
                self._target_mean = 0.0
                self._target_std = 1.0
                y_fit = pd.Series(values, index=data_train.index, name="target")
            else:
                self._target_mean = float(np.mean(values))
                std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                self._target_std = std if std > 0.0 else 1.0
                y_fit = pd.Series(
                    (values - self._target_mean) / self._target_std,
                    index=data_train.index,
                    name="target",
                )

        if groups is not None:
            assert accepts_groups, (
                f"{type(self.estimator).__name__}.fit does not accept biological groups"
            )
            self.estimator.fit(X, y_fit, groups=groups)
        elif accepts_groups:
            self.estimator.fit(X, y_fit, groups=None)
        else:
            self.estimator.fit(X, y_fit)

        if self.classification:
            raw = np.asarray(self.estimator.classes_)
            assert raw.ndim == 1 and raw.dtype.kind != "b", (
                f"Invalid estimator classes_: {raw.tolist()}"
            )
            if raw.dtype.kind in ("i", "u"):
                raw_classes = raw.astype(int)
            elif raw.dtype.kind == "f":
                assert np.isfinite(raw).all() and np.all(np.floor(raw) == raw), (
                    f"Non-integer float estimator classes_: {raw.tolist()}"
                )
                raw_classes = raw.astype(int)
            else:
                raise AssertionError(f"Non-integer estimator classes_: {raw.tolist()}")
            n_classes = len(self._label_encoder.classes_)
            assert len(raw_classes) == n_classes and set(raw_classes.tolist()) == set(
                range(n_classes)
            ), f"Estimator classes_ {raw_classes.tolist()} do not match 0..{n_classes - 1}"
            # Map estimator column order to canonical sorted original class labels.
            self._class_order = np.argsort(raw_classes)
            self._classes = self._label_encoder.classes_
        return self

    def _features(self, data_test: pd.DataFrame) -> pd.DataFrame:
        assert self._feature_columns is not None, "Estimator must be fitted before prediction"
        assert data_test.columns.is_unique, "Duplicate columns in test data"
        X = data_test.drop(columns="target") if "target" in data_test.columns else data_test
        assert list(X.columns) == self._feature_columns, (
            "Test feature columns do not match training features"
        )
        return X

    def predict_proba(self, data_test: pd.DataFrame) -> pd.DataFrame:
        assert self.classification, "predict_proba is only available for classification tasks"
        assert self._classes is not None and self._class_order is not None, (
            "Estimator must be fitted before prediction"
        )
        X = self._features(data_test)
        raw_proba = self.estimator.predict_proba(X)
        if isinstance(raw_proba, pd.DataFrame):
            assert raw_proba.index.equals(data_test.index), (
                "Estimator probability DataFrame index is misaligned"
            )
            assert raw_proba.columns.is_unique, "Estimator probability columns contain duplicates"
            assert list(raw_proba.columns) == list(self.estimator.classes_), (
                "Estimator probability DataFrame columns do not match classes_"
            )
            values = raw_proba.to_numpy(dtype=float)
        else:
            values = np.asarray(raw_proba, dtype=float)
        if (
            values.shape != (len(data_test), len(self._classes))
            or not np.isfinite(values).all()
            or (values < 0.0).any()
            or (values > 1.0).any()
            or not np.allclose(values.sum(axis=1), 1.0, rtol=0.0, atol=1e-6)
        ):
            raise ValueError("Invalid classification probabilities")
        values = values[:, self._class_order]
        return pd.DataFrame(values, index=data_test.index, columns=self._classes)

    def predict(self, data_test: pd.DataFrame) -> pd.Series:
        if self.classification:
            return self.predict_proba(data_test).idxmax(axis=1).rename("target")
        assert self._target_mean is not None and self._target_std is not None, (
            "Estimator must be fitted before prediction"
        )
        X = self._features(data_test)
        raw_pred = self.estimator.predict(X)
        if isinstance(raw_pred, (pd.Series, pd.DataFrame)):
            assert raw_pred.index.equals(data_test.index), (
                "Estimator prediction index is misaligned"
            )
        values = np.asarray(raw_pred, dtype=float)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.shape != (len(data_test),) or not np.isfinite(values).all():
            raise ValueError("Invalid regression predictions")
        values = values * self._target_std + self._target_mean
        return pd.Series(values, index=data_test.index, name="target")

    def get_fit_stats(self) -> dict:
        return {}
