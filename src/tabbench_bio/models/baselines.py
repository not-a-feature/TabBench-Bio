"""Native estimator factories for traditional ML and tabular deep learning baselines."""

import json
import os
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler

from tabbench_bio.tuning import selection_split

_CATEGORICAL_DTYPES = ["category", "object", "string", "bool", "boolean"]


def normalize_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    """Replace pandas nullable NA values in non-numeric columns with ``np.nan``."""
    cat_cols = list(X.select_dtypes(include=_CATEGORICAL_DTYPES).columns)
    if not cat_cols:
        return X
    out = X.copy()
    for col in cat_cols:
        series = out[col]
        out[col] = pd.Series(
            np.where(series.isna(), np.nan, series.astype(object)),
            index=out.index,
            dtype=object,
        )
    return out


def _categorical_encoder() -> Pipeline:
    return Pipeline(
        [
            ("normalize", FunctionTransformer(normalize_categoricals, validate=False)),
            (
                "columns",
                ColumnTransformer(
                    [
                        (
                            "cat",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value", unknown_value=np.nan
                            ),
                            make_column_selector(dtype_include=_CATEGORICAL_DTYPES),
                        )
                    ],
                    remainder="passthrough",
                ),
            ),
        ]
    )


def _imputed_scaled_pipeline(estimator) -> Pipeline:
    return Pipeline(
        [
            ("encode", _categorical_encoder()),
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("model", estimator),
        ]
    )


def _encoded_pipeline(estimator) -> Pipeline:
    return Pipeline([("encode", _categorical_encoder()), ("model", estimator)])


class _AdaptiveKNN(BaseEstimator):
    """KNN wrapper that clamps ``n_neighbors`` to the available training rows."""

    def __init__(self, estimator_cls, n_neighbors: int = 5, options: dict | None = None) -> None:
        assert isinstance(n_neighbors, int) and n_neighbors >= 1, (
            f"n_neighbors must be a positive int, got {n_neighbors!r}"
        )
        self.estimator_cls = estimator_cls
        self.n_neighbors = n_neighbors
        self.options = options

    def fit(self, X, y):
        assert len(X) >= 1, "Cannot fit KNN on empty training data"
        self.effective_n_neighbors_ = min(self.n_neighbors, len(X))
        options = {} if self.options is None else self.options
        self.model_ = self.estimator_cls(n_neighbors=self.effective_n_neighbors_, **options)
        self.model_.fit(X, y)
        if self.estimator_cls is KNeighborsClassifier:
            self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict(self, X):
        assert hasattr(self, "model_")
        return self.model_.predict(X)

    def predict_proba(self, X):
        assert hasattr(self, "model_")
        return self.model_.predict_proba(X)


def create_dummy(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
):
    assert not params, f"DUMMY does not accept parameters: {sorted(params)}"
    if task == "classification":
        return DummyClassifier(strategy="prior")
    assert task == "regression", f"Unsupported task: {task}"
    return DummyRegressor(strategy="mean")


def create_knn(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
):
    options = {"n_jobs": num_cpus, **params}
    n_neighbors = options.pop("n_neighbors", 5)
    if task == "classification":
        estimator = _AdaptiveKNN(KNeighborsClassifier, n_neighbors=n_neighbors, options=options)
    else:
        assert task == "regression", f"Unsupported task: {task}"
        estimator = _AdaptiveKNN(KNeighborsRegressor, n_neighbors=n_neighbors, options=options)
    return _imputed_scaled_pipeline(estimator)


def create_lr(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
):
    if task == "classification":
        options = {"max_iter": 1000, "random_state": random_state, **params}
        estimator = LogisticRegression(**options)
    else:
        assert task == "regression", f"Unsupported task: {task}"
        options = {"random_state": random_state, **params}
        estimator = Ridge(**options)
    return _imputed_scaled_pipeline(estimator)


def create_rf(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
):
    options = {"n_estimators": 300, "n_jobs": num_cpus, "random_state": random_state, **params}
    if task == "classification":
        return _encoded_pipeline(RandomForestClassifier(**options))
    assert task == "regression", f"Unsupported task: {task}"
    return TransformedTargetRegressor(
        regressor=_encoded_pipeline(RandomForestRegressor(**options)),
        transformer=StandardScaler(),
    )


def create_xt(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
):
    options = {"n_estimators": 300, "n_jobs": num_cpus, "random_state": random_state, **params}
    if task == "classification":
        return _encoded_pipeline(ExtraTreesClassifier(**options))
    assert task == "regression", f"Unsupported task: {task}"
    return TransformedTargetRegressor(
        regressor=_encoded_pipeline(ExtraTreesRegressor(**options)),
        transformer=StandardScaler(),
    )


class _CheckedXGB(BaseEstimator):
    """XGBoost wrapper that verifies CUDA execution when GPU execution was requested."""

    def __init__(self, estimator, *, require_cuda: bool = False) -> None:
        self.estimator = estimator
        self.require_cuda = require_cuda

    def fit(self, X, y):
        self.estimator.fit(X, y)
        if self.require_cuda:
            booster_cfg = json.loads(self.estimator.get_booster().save_config())
            actual_device = booster_cfg["learner"]["generic_param"]["device"]
            if not str(actual_device).startswith("cuda"):
                raise RuntimeError(
                    f"XGB requested CUDA execution, but XGBoost ran on {actual_device!r}."
                )
        if hasattr(self.estimator, "classes_"):
            self.classes_ = np.asarray(self.estimator.classes_)
        self.fitted_ = True
        return self

    def predict(self, X):
        assert hasattr(self, "fitted_")
        return self.estimator.predict(X)

    def predict_proba(self, X):
        assert hasattr(self, "fitted_")
        return self.estimator.predict_proba(X)


def create_xgb(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
):
    xgboost = import_module("xgboost")
    require_cuda = device == "cuda"
    if require_cuda:
        build_info = xgboost.build_info()
        if not build_info["USE_CUDA"]:
            raise RuntimeError("XGB requested a GPU, but the installed xgboost lacks CUDA support.")
        if "CUDA_VISIBLE_DEVICES" in os.environ and os.environ["CUDA_VISIBLE_DEVICES"] == "":
            raise RuntimeError("XGB requested a GPU, but CUDA_VISIBLE_DEVICES is empty.")
    options = {
        "tree_method": "hist",
        "device": "cuda" if require_cuda else "cpu",
        "n_jobs": num_cpus,
        "random_state": random_state,
        "verbosity": 0,
        **params,
    }
    if task == "classification":
        return _encoded_pipeline(
            _CheckedXGB(xgboost.XGBClassifier(**options), require_cuda=require_cuda)
        )
    assert task == "regression", f"Unsupported task: {task}"
    return TransformedTargetRegressor(
        regressor=_encoded_pipeline(
            _CheckedXGB(xgboost.XGBRegressor(**options), require_cuda=require_cuda)
        ),
        transformer=StandardScaler(),
    )


class _PyTabKitEstimator:
    """Wrap PyTabKit with inner-train-only preprocessing, target scaling, and group holdout."""

    def __init__(self, estimator, *, classification: bool, random_state: int) -> None:
        self.estimator = estimator
        self.classification = classification
        self.random_state = random_state
        self._cat_cols: list = []
        self._cat_encoder: OrdinalEncoder | None = None
        self._imputer: SimpleImputer | None = None
        self._target_mean: float = 0.0
        self._target_std: float = 1.0
        self.classes_: np.ndarray | None = None

    def _fit_preprocess(self, X: pd.DataFrame) -> pd.DataFrame:
        normalized = normalize_categoricals(X)
        self._cat_cols = list(normalized.select_dtypes(include=_CATEGORICAL_DTYPES).columns)
        encoded = normalized.copy()
        if self._cat_cols:
            self._cat_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=np.nan
            )
            encoded[self._cat_cols] = self._cat_encoder.fit_transform(
                normalized[self._cat_cols]
            ).astype(np.float64)
        else:
            self._cat_encoder = None
        self._imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        values = self._imputer.fit_transform(encoded.to_numpy(dtype=np.float64, na_value=np.nan))
        return pd.DataFrame(values, index=X.index, columns=X.columns)

    def _transform_preprocess(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._imputer is not None
        normalized = normalize_categoricals(X)
        encoded = normalized.copy()
        if self._cat_encoder is not None:
            encoded[self._cat_cols] = self._cat_encoder.transform(
                normalized[self._cat_cols]
            ).astype(np.float64)
        values = self._imputer.transform(encoded.to_numpy(dtype=np.float64, na_value=np.nan))
        return pd.DataFrame(values, index=X.index, columns=X.columns)

    def fit(self, X: pd.DataFrame, y: pd.Series, *, groups: pd.Series | None = None):
        frame = X.copy()
        frame["target"] = y
        val_fraction = 0.2
        if self.classification:
            n_classes = int(y.nunique())
            if int(len(frame) * val_fraction) < n_classes and len(frame) >= 2 * n_classes:
                val_fraction = n_classes / len(frame)
        split_spec = {"validation_fraction": val_fraction, "seed": self.random_state}
        train_idx, valid_idx = selection_split(frame, groups, split_spec, self.classification)
        X_tr = self._fit_preprocess(X.iloc[train_idx])
        X_val = self._transform_preprocess(X.iloc[valid_idx])
        y_tr = y.iloc[train_idx]
        y_val = y.iloc[valid_idx]
        if not self.classification:
            raw_tr = y_tr.to_numpy(dtype=float)
            self._target_mean = float(np.mean(raw_tr))
            std = float(np.std(raw_tr, ddof=1)) if len(raw_tr) > 1 else 0.0
            self._target_std = std if std > 0.0 else 1.0
            y_tr = pd.Series(
                (raw_tr - self._target_mean) / self._target_std, index=y_tr.index, name="target"
            )
            y_val = pd.Series(
                (y_val.to_numpy(dtype=float) - self._target_mean) / self._target_std,
                index=y_val.index,
                name="target",
            )
        self.estimator.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)
        if self.classification:
            self.classes_ = np.asarray(self.estimator.classes_)
        return self

    def predict(self, X: pd.DataFrame):
        preds = self.estimator.predict(self._transform_preprocess(X))
        if not self.classification:
            return np.asarray(preds, dtype=float) * self._target_std + self._target_mean
        return preds

    def predict_proba(self, X: pd.DataFrame):
        return self.estimator.predict_proba(self._transform_preprocess(X))


def _create_pytabkit(
    clf_name: str,
    reg_name: str,
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _PyTabKitEstimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    est_name = clf_name if task == "classification" else reg_name
    pytabkit = import_module("pytabkit")
    torch_mod = import_module("torch")
    if device == "cuda" and not torch_mod.cuda.is_available():
        raise RuntimeError(f"{est_name} requested a GPU, but CUDA is unavailable.")
    options = {
        "device": "cuda:0" if device == "cuda" else "cpu",
        "n_threads": num_cpus,
        "random_state": random_state,
        "n_cv": 1,
        "n_refit": 0,
        "verbosity": 0,
        **params,
    }
    estimator = vars(pytabkit)[est_name](**options)
    return _PyTabKitEstimator(
        estimator,
        classification=task == "classification",
        random_state=random_state,
    )


def create_realmlp(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _PyTabKitEstimator:
    return _create_pytabkit(
        "RealMLP_TD_Classifier",
        "RealMLP_TD_Regressor",
        task,
        num_cpus=num_cpus,
        device=device,
        random_state=random_state,
        params=params,
        time_limit=time_limit,
    )


def create_tabm(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _PyTabKitEstimator:
    return _create_pytabkit(
        "TabM_D_Classifier",
        "TabM_D_Regressor",
        task,
        num_cpus=num_cpus,
        device=device,
        random_state=random_state,
        params=params,
        time_limit=time_limit,
    )
