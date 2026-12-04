"""Native estimator factory for LimiX-2 with training-only preprocessing."""

import json
from importlib.resources import files

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import HF_HUB_CACHE
from inference.v2_0.predictor import LimiXPredictor
from inference.v2_0.preprocess import (
    CategoricalFeatureEncoder,
    FilterValidFeatures,
    PolynomialInteractionGenerator,
)
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OrdinalEncoder

from tabbench_bio.models._tfm import torch_device
from tabbench_bio.models.baselines import normalize_categoricals

CHECKPOINT_REVISION = "de07b679e74a41b50b9de18251a8fa245e537440"


class _TrainOnlyFilter(FilterValidFeatures):
    def fit(self, x, categorical_features, seed, y, **kwargs):
        train = x[: len(y)]
        self.valid_features = (~np.all(train == train[:1], axis=0)) & (~np.isnan(train).all(axis=0))
        self.invalid_indices = ~self.valid_features
        assert self.valid_features.any(), "LimiX-2: no non-constant training features."
        self.categorical_idx = [
            new
            for new, old in enumerate(np.flatnonzero(self.valid_features))
            if old in categorical_features
        ]
        return self.categorical_idx


class _TrainOnlyEncoder(CategoricalFeatureEncoder):
    def fit_transform(self, x, categorical_features, seed, *, y, **kwargs):
        train, indices = super().fit_transform(x[: len(y)], categorical_features, seed)
        query = x[len(y) :]
        if self.transformer is not None:
            query = self.transformer.transform(query)
            if self.encoding_strategy.endswith("_shuffled"):
                for column, permutation in self.category_mappings.items():
                    known = ~np.isnan(query[:, column])
                    query[known, column] = permutation[query[known, column].astype(int)]
        return np.concatenate([train, query]), indices


class _TrainOnlyInteractions(PolynomialInteractionGenerator):
    def fit(self, x, categorical_features, seed, *, y, **kwargs):
        return super().fit(x[: len(y)], categorical_features, seed)


class _Predictor(LimiXPredictor):
    class CacheManager(LimiXPredictor.CacheManager):
        def __init__(self, cache_dir):
            # Upstream creates its hard-coded directory even with use_data_cache=False.
            super().__init__(cache_dir=HF_HUB_CACHE + "/limix-preprocess")

    def predict(self, x_train, y_train, x_test, **kwargs):
        self._train_rows = len(y_train)
        return super().predict(x_train, y_train, x_test, **kwargs)

    def get_categorical_features_indices(self, x):
        return super().get_categorical_features_indices(x[: self._train_rows])

    def convert_category2num(self, x, **kwargs):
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
        encoder.fit(normalized.iloc[: self._train_rows])
        return encoder.transform(normalized).astype(np.float64)

    def build_preprocess_pipeline(self):
        super().build_preprocess_pipeline()
        for pipeline in self.preprocess_pipelines:
            for index, step in enumerate(pipeline):
                if isinstance(step, FilterValidFeatures):
                    pipeline[index] = _TrainOnlyFilter()
                elif isinstance(step, CategoricalFeatureEncoder):
                    pipeline[index] = _TrainOnlyEncoder(
                        encoding_strategy=step.encoding_strategy,
                        onehot_size_fallback=step.onehot_size_fallback,
                    )
                elif isinstance(step, PolynomialInteractionGenerator):
                    pipeline[index] = _TrainOnlyInteractions(
                        max_interaction_features=step.max_interactions,
                    )


class _LimiX2Estimator:
    def __init__(self, task: str, *, fit_device: str, num_cpus: int) -> None:
        self.regression = task == "regression"
        self.fit_device = fit_device
        self.num_cpus = num_cpus
        self._train_X = None
        self._train_y = None
        self.model = None
        self.classes_: np.ndarray | None = None

    def fit(self, X, y):
        self._train_y = np.asarray(y).copy()
        if not self.regression:
            classes = np.unique(self._train_y)
            if not 2 <= len(classes) <= 10:
                raise ValueError(
                    "LimiX-2 supports 2-10 classes; it does not merge or drop classes."
                )
            self.classes_ = classes
        self._train_X = X.copy()
        task = "reg" if self.regression else "cls"
        config = json.loads(
            files("config").joinpath(f"{task}_default_noretrieval_v2.json").read_text()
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
            preprocess_num_jobs=self.num_cpus,
            seed=0,
        )
        return self

    def predict_proba(self, X):
        assert not self.regression and self.model is not None and self.classes_ is not None
        proba = np.asarray(
            self.model.predict(self._train_X, self._train_y, X, task_type="Classification")
        )
        assert np.array_equal(self.model.classes, self.classes_), (
            "LimiX-2 probability columns do not match training classes."
        )
        return proba

    def predict(self, X):
        assert self.model is not None
        if self.regression:
            return np.asarray(
                self.model.predict(self._train_X, self._train_y, X, task_type="Regression")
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
    return _LimiX2Estimator(task, fit_device=fit_device, num_cpus=num_cpus)
