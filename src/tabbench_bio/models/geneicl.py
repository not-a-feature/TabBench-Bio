"""Native estimator factory for GeneICL's released seed-0 checkpoint."""

import numpy as np
from geneicl import CKPT, GeneICL

from tabbench_bio.io_utils import sha256_file
from tabbench_bio.models._tfm import CategoricalEncoder, torch_device

CHECKPOINT_SHA256 = "52609d58f5bb71850998bce8623404166cd651fcac1d450516cbd4eda7c858da"


class _GeneICLEstimator:
    def __init__(self, task: str, *, fit_device: str) -> None:
        self.regression = task == "regression"
        self.fit_device = fit_device
        self._encoder: CategoricalEncoder | None = None
        self.model: GeneICL | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X, y):
        if not self.regression:
            classes = np.unique(y)
            if not 2 <= len(classes) <= 10:
                raise ValueError(
                    "GeneICL supports 2-10 classes; it does not merge or drop classes."
                )
        assert sha256_file(CKPT) == CHECKPOINT_SHA256, "Unexpected GeneICL seed-0 checkpoint."
        self._encoder = CategoricalEncoder()
        train = self._encoder.fit_transform(X).to_numpy(dtype=np.float32, na_value=np.nan)
        self.model = GeneICL(
            mode="regression" if self.regression else "classification",
            ckpt=CKPT,
            device=self.fit_device,
            ensemble_seed=None,
        )
        self.model.fit(train, y)
        if not self.regression:
            self.classes_ = np.asarray(self.model.classes_)
        return self

    def predict(self, X):
        assert self._encoder is not None and self.model is not None
        query = self._encoder.transform(X).to_numpy(dtype=np.float32, na_value=np.nan)
        return self.model.predict(query)

    def predict_proba(self, X):
        assert not self.regression and self._encoder is not None and self.model is not None
        query = self._encoder.transform(X).to_numpy(dtype=np.float32, na_value=np.nan)
        return self.model.predict_proba(query)


def create_geneicl(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _GeneICLEstimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"GENEICL does not accept parameters: {sorted(params)}"
    fit_device = torch_device(device, num_cpus, "GeneICL")
    return _GeneICLEstimator(task, fit_device=fit_device)
