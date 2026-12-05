"""Native estimator factory for LimiX-2 (V2.0.0) with training-only categorical normalization."""

import json
from importlib.resources import files

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import HF_HUB_CACHE
from ldm_limix.inference.v2_0.predictor import LimiXPredictor
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OrdinalEncoder

from tabbench_bio.models._tfm import torch_device
from tabbench_bio.models.baselines import normalize_categoricals

CHECKPOINT_REVISION = "de07b679e74a41b50b9de18251a8fa245e537440"


class _Predictor(LimiXPredictor):
    def convert_category2num(self, x, dtype=np.float64, placeholder="", train_rows=None):
        normalized = normalize_categoricals(x)
        encoder = ColumnTransformer(
            [
                (
                    "category",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
                    make_column_selector(
                        dtype_include=["category", "object", "string", "bool", "boolean"]
                    ),
                )
            ],
            remainder="passthrough",
        )
        n_train = len(normalized) if train_rows is None else int(train_rows)
        assert 1 <= n_train <= len(normalized), f"Invalid train_rows={train_rows}"
        encoder.fit(normalized.iloc[:n_train])
        return encoder.transform(normalized).astype(dtype)


class _LimiX2Estimator:
    def __init__(self, task: str, *, fit_device: str, num_cpus: int, random_state: int) -> None:
        self.regression = task == "regression"
        self.fit_device = fit_device
        self.num_cpus = num_cpus
        self.random_state = random_state
        self._train_X = None
        self._train_y = None
        self.model = None
        self.classes_: np.ndarray | None = None

    def prepare(self) -> None:
        if self.model is not None:
            return
        task = "reg" if self.regression else "cls"
        config = json.loads(
            files("ldm_limix.config").joinpath(f"{task}_default_noretrieval_v2.json").read_text()
        )
        # An OOM must not silently shrink SVD or discard ensemble members.
        config["adaptive_svd"]["retry_on_cuda_resource_error"] = False
        checkpoint = hf_hub_download(
            repo_id="stable-ai/LimiX-2",
            filename="LimiX-2.ckpt",
            revision=CHECKPOINT_REVISION,
        )
        self.model = _Predictor(
            device=torch.device(self.fit_device),
            model_path=checkpoint,
            inference_config=config,
            inference_with_DDP=False,
            gpu_ids=[0] if self.fit_device.startswith("cuda") else None,
            use_data_cache=False,
            cache_dir=HF_HUB_CACHE + "/limix-preprocess",
            preprocess_num_jobs=self.num_cpus,
            seed=self.random_state,
        )

    def fit(self, X, y):
        self._train_y = np.asarray(y).copy()
        if not self.regression:
            classes = np.unique(self._train_y)
            if not 2 <= len(classes) <= 10:
                raise ValueError(
                    "LimiX-2 supports 2-10 classes; it does not merge or drop classes."
                )
            self.classes_ = classes
        self._train_X = normalize_categoricals(X.copy())
        self.prepare()
        return self

    def predict_proba(self, X):
        assert not self.regression and self.model is not None and self.classes_ is not None
        proba = np.asarray(
            self.model.predict(
                self._train_X, self._train_y, normalize_categoricals(X), task_type="Classification"
            )
        )
        assert np.array_equal(self.model.classes, self.classes_), (
            "LimiX-2 probability columns do not match training classes."
        )
        return proba

    def predict(self, X):
        assert self.model is not None
        if self.regression:
            return np.asarray(
                self.model.predict(
                    self._train_X, self._train_y, normalize_categoricals(X), task_type="Regression"
                )
            )
        assert self.classes_ is not None
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def create_limix_2(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _LimiX2Estimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"LIMIX-2 does not accept parameters: {sorted(params)}"
    fit_device = torch_device(device, num_cpus, "LimiX-2")
    return _LimiX2Estimator(
        task, fit_device=fit_device, num_cpus=num_cpus, random_state=random_state
    )
