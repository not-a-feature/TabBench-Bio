"""Shared helpers for PyTorch and tabular foundation model adapters."""

from importlib import import_module

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OrdinalEncoder

from tabbench_bio.models.baselines import normalize_categoricals

_CATEGORICAL_DTYPES = ("category", "object", "string", "bool", "boolean")


def torch_device(device: str, num_cpus: int, model_name: str) -> str:
    """Validate execution device, set PyTorch CPU threads, and fail fast if CUDA is missing."""
    assert num_cpus >= 1, f"num_cpus must be >= 1, got {num_cpus}"
    assert device in ("cpu", "cuda"), f"Invalid device for {model_name}: {device!r}"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"{model_name} requested a GPU, but CUDA is unavailable.")
    torch.set_num_threads(num_cpus)
    return "cuda:0" if device == "cuda" else "cpu"


def wrap_many_class(
    estimator,
    n_classes: int,
    max_classes: int = 10,
    *,
    random_state: int,
):
    """Wrap *estimator* with ECOC ``ManyClassClassifier`` when *n_classes* exceeds *max_classes*."""
    assert n_classes >= 2, f"Expected at least 2 classes, got {n_classes}"
    assert isinstance(random_state, int) and not isinstance(random_state, bool), (
        f"random_state must be an int, got {random_state!r}"
    )
    if n_classes <= max_classes:
        return estimator
    many_class = import_module("tabpfn_extensions.many_class").ManyClassClassifier
    return many_class(estimator=estimator, alphabet_size=max_classes, random_state=random_state)


class CategoricalEncoder:
    """Train-only ordinal encoding for non-numeric columns, preserving column order."""

    def __init__(self) -> None:
        self._columns: list[str] = []
        self.cat_indices_: list[int] = []
        self._encoder: OrdinalEncoder | None = None

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        normalized = normalize_categoricals(X)
        self._columns = list(normalized.select_dtypes(include=list(_CATEGORICAL_DTYPES)).columns)
        self.cat_indices_ = [normalized.columns.get_loc(col) for col in self._columns]
        if not self._columns:
            self._encoder = None
            return normalized
        self._encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        encoded = normalized.copy()
        encoded[self._columns] = self._encoder.fit_transform(normalized[self._columns]).astype(
            np.float64
        )
        return encoded

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self._encoder is None:
            return X
        normalized = normalize_categoricals(X)
        encoded = normalized.copy()
        encoded[self._columns] = self._encoder.transform(normalized[self._columns]).astype(
            np.float64
        )
        return encoded
