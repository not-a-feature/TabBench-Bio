"""Optional AutoGluon reference wrapper (strictly for the ``AUTOGLUON`` key).

Peer models run directly through :class:`tabbench_bio.models.estimator.EstimatorModel`
without AutoGluon. This module is imported lazily only when ``AUTOGLUON`` is requested.
"""

import logging
import os
import shutil
import uuid
from typing import Any

import numpy as np
import torch
from pandas import DataFrame, Series

from tabbench_bio.dataset import TaskType
from tabbench_bio.metrics import PRIMARY_CLF_METRIC, PRIMARY_REG_METRIC
from tabbench_bio.models.estimator import resolve_num_cpus

try:
    from autogluon.common import TabularDataset
    from autogluon.tabular import TabularPredictor
except ImportError as _ag_err:
    raise ImportError(
        "Running the AUTOGLUON reference requires the optional autogluon environment. "
        "Install with: pip install -r environments/autogluon.txt"
    ) from _ag_err

logger = logging.getLogger(__name__)

# Reserve 10% of the total wall-clock unit budget for inference so AutoGluon's
# preset does not exhaust 100% of the budget during fit() and time out on predict.
_FIT_BUDGET_FRACTION = 0.9


class AutoGluonModel:
    """Minimal AutoGluon wrapper for the native ``AUTOGLUON`` AutoML reference."""

    def __init__(
        self,
        models: list[str] = ("AUTOGLUON",),
        task_type: TaskType = TaskType.Regression,
        autogluon_time_limit: int = 60,
        autogluon_presets: str = "extreme",
        autogluon_path: str | None = None,
        device: str = "cpu",
    ) -> None:
        self.models = list(models)
        assert [m.upper() for m in self.models] == ["AUTOGLUON"], (
            f"AutoGluonModel only supports the AUTOGLUON AutoML reference, got {self.models}"
        )
        assert device in ("cpu", "cuda"), f"Invalid device: {device!r}"
        self.device = device
        self.task_type = task_type
        if task_type == TaskType.Regression:
            self.metric: str = PRIMARY_REG_METRIC
            self.problem_type: str | None = "regression"
        elif task_type == TaskType.Classification:
            self.metric = PRIMARY_CLF_METRIC
            self.problem_type = None
        else:
            raise ValueError(f"Unsupported task type: {task_type}")

        assert autogluon_time_limit > 0, f"time_limit must be > 0, got {autogluon_time_limit}"
        self.label = "target"
        self.autogluon_path = os.path.join(
            autogluon_path or os.path.join(".cache", "autogluon"),
            uuid.uuid4().hex,
        )
        self.time_limit = autogluon_time_limit
        self.fit_time_limit = min(
            float(autogluon_time_limit),
            max(1.0, float(autogluon_time_limit) * _FIT_BUDGET_FRACTION),
        )
        self.presets: Any = autogluon_presets
        self._leaderboard: DataFrame | None = None
        self._train_classes: set | None = None
        self.predictor: TabularPredictor | None = None

        if os.path.exists(self.autogluon_path):
            shutil.rmtree(self.autogluon_path)

    def fit(
        self,
        data_train: DataFrame,
        raise_on_no_models_fitted: bool = True,
        *,
        groups: Series | None = None,
    ) -> TabularPredictor:
        num_cpus = resolve_num_cpus()
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("AUTOGLUON requested a GPU, but CUDA is unavailable.")
        num_gpus = 1 if self.device == "cuda" else 0

        fit_args: dict[str, Any] = {
            "time_limit": self.fit_time_limit,
            "presets": self.presets,
            "raise_on_no_models_fitted": raise_on_no_models_fitted,
            "verbosity": 2,
            "num_gpus": num_gpus,
            "num_cpus": num_cpus,
        }

        tabular_data = TabularDataset(data_train)

        if self.problem_type is None:
            classes = set(tabular_data[self.label].dropna().unique())
            n_classes = len(classes)
            assert n_classes >= 2, f"{n_classes} class(es) in the training split; cannot fit."
            self._train_classes = classes
            self.problem_type = "binary" if n_classes == 2 else "multiclass"

        predictor_args: dict[str, Any] = {}
        if groups is not None:
            assert groups.index.equals(data_train.index), "Training groups are misaligned"
            assert not groups.isna().any(), "Missing biological training groups"
            if groups.nunique() < len(groups):
                assert groups.nunique() >= 2, (
                    "Internal validation needs at least two biological groups"
                )
                if self.problem_type in ("binary", "multiclass"):
                    class_groups = DataFrame({"label": data_train[self.label], "group": groups})
                    assert class_groups.groupby("label")["group"].nunique().min() >= 2, (
                        "Internal validation requires each class in at least two biological groups"
                    )
                group_column = "__tabbench_biological_group__"
                assert group_column not in tabular_data.columns
                tabular_data = tabular_data.copy()
                tabular_data[group_column] = groups
                fit_args["validation_structure"] = {"group_on": group_column}
                predictor_args["learner_kwargs"] = {"ignored_columns": [group_column]}

        self.predictor = TabularPredictor(
            label=self.label,
            eval_metric=self.metric,
            problem_type=self.problem_type,
            path=self.autogluon_path,
            **predictor_args,
        )
        self.predictor.fit(tabular_data, **fit_args)

        self._leaderboard = self.predictor.leaderboard(silent=True)
        if self._leaderboard is not None and not self._leaderboard.empty:
            lb_str = self._leaderboard[["model", "score_val", "fit_time"]].to_string(index=False)
            logger.info("AutoGluon leaderboard:\n%s", lb_str)

        return self.predictor

    def predict(self, data_test: DataFrame) -> Series:
        assert self.predictor is not None
        test_input = (
            data_test if isinstance(data_test, TabularDataset) else TabularDataset(data_test)
        )
        predictions = self.predictor.predict(test_input)
        assert predictions.index.equals(data_test.index), "AutoGluon predictions misaligned"
        if self.problem_type == "regression":
            values = np.asarray(predictions, dtype=float)
            if values.shape != (len(data_test),) or not np.isfinite(values).all():
                raise ValueError("Invalid regression predictions")
        return predictions.rename("target")

    def predict_proba(self, data_test: DataFrame) -> DataFrame:
        assert self.predictor is not None
        if self.problem_type == "regression":
            raise ValueError("predict_proba is not available for regression tasks.")
        test_input = (
            data_test if isinstance(data_test, TabularDataset) else TabularDataset(data_test)
        )
        proba = self.predictor.predict_proba(test_input)
        assert proba.index.equals(data_test.index), "AutoGluon probabilities misaligned"
        assert proba.columns.is_unique, "AutoGluon probability columns contain duplicates"
        if self._train_classes is not None:
            assert set(proba.columns) == self._train_classes and len(proba.columns) == len(
                self._train_classes
            ), "AutoGluon probability columns do not match training classes"
        values = np.asarray(proba, dtype=float)
        expected_cols = (
            len(self._train_classes) if self._train_classes is not None else proba.shape[1]
        )
        if (
            values.ndim != 2
            or values.shape != (len(data_test), expected_cols)
            or not np.isfinite(values).all()
            or (values < 0.0).any()
            or (values > 1.0).any()
            or not np.allclose(values.sum(axis=1), 1.0, rtol=0.0, atol=1e-6)
        ):
            raise ValueError("Invalid classification probabilities")
        return proba

    def predict_from_proba(self, y_proba: DataFrame) -> Series:
        """Derive labels from probabilities, preserving AutoGluon's calibrated decision threshold."""
        assert self.predictor is not None
        labels = self.predictor.predict_from_proba(y_proba)
        assert labels.index.equals(y_proba.index), "AutoGluon labels misaligned with probabilities"
        return labels.rename("target")

    def get_fit_stats(self) -> dict:
        lb = self._leaderboard
        if lb is None or lb.empty:
            return {}
        n_total = len(lb)
        is_ensemble = lb["model"].str.contains("Ensemble|Stack", case=False, na=False)
        n_base = int((~is_ensemble).sum())
        if "fit_time_marginal" in lb.columns:
            ag_total = float(lb["fit_time_marginal"].sum())
        elif "fit_time" in lb.columns:
            ag_total = float(lb.loc[~is_ensemble, "fit_time"].sum())
        else:
            ag_total = None
        ag_per = (ag_total / n_base) if (ag_total is not None and n_base > 0) else None
        return {
            "n_models_trained": n_total,
            "n_base_models": n_base,
            "ag_total_fit_time_s": round(ag_total, 3) if ag_total is not None else None,
            "ag_time_per_model_s": round(ag_per, 3) if ag_per is not None else None,
        }
