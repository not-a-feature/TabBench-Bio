"""Native estimator factory for GeneICL 1.1.0 task-specific seed-0 checkpoints."""

import numpy as np
from geneicl import CKPT_CLS, CKPT_REG, GeneICL

from tabbench_bio.io_utils import sha256_file
from tabbench_bio.models._tfm import CategoricalEncoder, torch_device

CLS_CHECKPOINT_SHA256 = "50aba0534331e081a4ad3169b31477d78cb1189e63289f5ae8b1a10455e1629f"
REG_CHECKPOINT_SHA256 = "326fc5968ffe50e615d22ad44a329846ab2f6c02de76829586926460d65b74d0"


class _GeneICLEstimator:
    def __init__(self, task: str, *, fit_device: str) -> None:
        self.regression = task == "regression"
        self.fit_device = fit_device
        self._encoder: CategoricalEncoder | None = None
        self.model: GeneICL | None = None
        self.classes_: np.ndarray | None = None

    def prepare(self) -> None:
        if self.model is not None:
            return
        ckpt = CKPT_REG if self.regression else CKPT_CLS
        expected_sha256 = REG_CHECKPOINT_SHA256 if self.regression else CLS_CHECKPOINT_SHA256
        assert sha256_file(ckpt) == expected_sha256, "Unexpected GeneICL seed-0 checkpoint."
        self.model = GeneICL(
            mode="regression" if self.regression else "classification",
            ckpt=ckpt,
            device=self.fit_device,
            inference="normal",
        )

    def fit(self, X, y):
        self.prepare()
        assert self.model is not None
        self._encoder = CategoricalEncoder()
        train = self._encoder.fit_transform(X).to_numpy(dtype=np.float32, na_value=np.nan)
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
