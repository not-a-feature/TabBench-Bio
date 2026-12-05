"""Native estimator factory for FirePFN's public classification checkpoint."""

import os
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from firepfn import FirePFNClassifier
from firepfn.encoding import make_dataframe_classifier
from huggingface_hub import hf_hub_download

from tabbench_bio.io_utils import sha256_file
from tabbench_bio.models._tfm import torch_device

CHECKPOINT_REVISION = "c8316693a5d194eed061b16795769a60e4581ee7"
CHECKPOINT_SHA256 = "26bf4c1c167187a974bd1d32e22328b3d400a108912806bc0cd0bf4440727238"


def _normalize_nullable_numerics(X: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas nullable numeric columns to float64 with ``np.nan``."""
    nullable_num = [
        col
        for col in X.columns
        if isinstance(X[col].dtype, pd.api.extensions.ExtensionDtype)
        and pd.api.types.is_numeric_dtype(X[col].dtype)
        and not pd.api.types.is_bool_dtype(X[col].dtype)
    ]
    if not nullable_num:
        return X
    out = X.copy()
    for col in nullable_num:
        out[col] = out[col].to_numpy(dtype=np.float64, na_value=np.nan)
    return out


class _FirePFNDataFrameEstimator:
    """Wrap FirePFN's DataFrame classifier with nullable numeric ``pd.NA`` normalization."""

    def __init__(self, classifier) -> None:
        self.model = classifier
        self.classes_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, y):
        self.model.fit(_normalize_nullable_numerics(X), y)
        self.classes_ = np.asarray(self.model.classes_)
        return self

    def predict(self, X: pd.DataFrame):
        return self.model.predict(_normalize_nullable_numerics(X))

    def predict_proba(self, X: pd.DataFrame):
        return self.model.predict_proba(_normalize_nullable_numerics(X))


@cache
def _checkpoint() -> str:
    if "FIREPFN_MODEL_PATH" in os.environ:
        checkpoint = os.environ["FIREPFN_MODEL_PATH"]
    else:
        checkpoint = hf_hub_download("LUHAI/FirePFN", "fire-pfn.ckpt", revision=CHECKPOINT_REVISION)
    if sha256_file(Path(checkpoint)) != CHECKPOINT_SHA256:
        raise ValueError(f"FirePFN checkpoint checksum mismatch: {checkpoint}")
    return checkpoint


def create_firepfn(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _FirePFNDataFrameEstimator:
    assert task == "classification", f"FirePFN supports classification only, got {task}"
    assert not params, f"FIREPFN does not accept parameters: {sorted(params)}"
    fit_device = torch_device(device, num_cpus, "FirePFN")
    classifier = make_dataframe_classifier(
        FirePFNClassifier(
            model_path=_checkpoint(),
            device=fit_device,
            n_estimators=2,
            max_features=200,
            feature_selection="f_classif_sub",
            max_context_rows=100_000,
            random_state=random_state,
        )
    )
    return _FirePFNDataFrameEstimator(classifier)
