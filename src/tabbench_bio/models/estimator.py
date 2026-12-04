"""Use a native estimator on the complete prepared training partition."""

from importlib import import_module

import numpy as np
import pandas as pd

from tabbench_bio.dataset import TaskType
from tabbench_bio.model_registry import MODEL_REGISTRY, canonical_model_key


def estimator_factory(key):
    spec = MODEL_REGISTRY.get(canonical_model_key(key))
    if spec is None or spec.estimator is None:
        return None
    module, factory = spec.estimator.split(":")
    return getattr(import_module(module), factory)


class EstimatorModel:
    def __init__(self, factory, task_type):
        self.classification = task_type == TaskType.Classification
        self.estimator = factory("classification" if self.classification else "regression")

    def fit(self, data_train, *, groups=None):
        self.estimator.fit(data_train.drop(columns="target"), data_train["target"])

    def predict(self, data_test):
        if self.classification:
            probabilities = self.predict_proba(data_test)
            prediction = probabilities.idxmax(axis=1)
        else:
            values = np.asarray(self.estimator.predict(data_test.drop(columns="target")))
            if values.shape != (len(data_test),) or not np.isfinite(values).all():
                raise ValueError("Invalid regression predictions")
            prediction = pd.Series(values, index=data_test.index)
        return prediction.rename("target")

    def predict_proba(self, data_test):
        values = np.asarray(self.estimator.predict_proba(data_test.drop(columns="target")))
        classes = self.estimator.classes_
        if (
            values.shape != (len(data_test), len(classes))
            or not np.isfinite(values).all()
            or (values < 0).any()
            or not np.allclose(values.sum(axis=1), 1, atol=1e-5)
        ):
            raise ValueError("Invalid classification probabilities")
        return pd.DataFrame(values, index=data_test.index, columns=classes)

    def get_fit_stats(self):
        return {}
