"""AutoGluon adapter for FirePFN's public classification checkpoint."""

import os
from functools import cache
from pathlib import Path

import numpy as np
import torch
from autogluon.core.models import AbstractModel
from firepfn import FirePFNClassifier
from huggingface_hub import hf_hub_download

from tabbench_bio.io_utils import sha256_file

CHECKPOINT_REVISION = "c8316693a5d194eed061b16795769a60e4581ee7"
CHECKPOINT_SHA256 = "26bf4c1c167187a974bd1d32e22328b3d400a108912806bc0cd0bf4440727238"


@cache
def _checkpoint():
    if "FIREPFN_MODEL_PATH" in os.environ:
        checkpoint = os.environ["FIREPFN_MODEL_PATH"]
    else:
        checkpoint = hf_hub_download("LUHAI/FirePFN", "fire-pfn.ckpt", revision=CHECKPOINT_REVISION)
    if sha256_file(Path(checkpoint)) != CHECKPOINT_SHA256:
        raise ValueError(f"FirePFN checkpoint checksum mismatch: {checkpoint}")
    return checkpoint


class FirePFNModel(AbstractModel):
    ag_key = "FIREPFN"
    ag_name = "FirePFN"

    def _fit(self, X, y, num_cpus=1, num_gpus=0, **kwargs):
        assert self.problem_type in self.supported_problem_types()
        assert num_cpus >= 1
        if num_gpus and not torch.cuda.is_available():
            raise RuntimeError("FirePFN requested a GPU, but CUDA is unavailable.")
        torch.set_num_threads(num_cpus)
        self._fit_device = "cuda:0" if num_gpus else "cpu"
        self.model = FirePFNClassifier(
            model_path=_checkpoint(),
            device=self._fit_device,
            n_estimators=2,
            max_features=200,
            feature_selection="f_classif_sub",
            max_context_rows=100_000,
            random_state=0,
        )
        self.model.fit(self.preprocess(X), y)
        assert np.array_equal(self.model.classes_, np.arange(self.num_classes)), (
            "FirePFN probabilities must follow AutoGluon's class order."
        )

    def _predict_proba(self, X, **kwargs):
        prediction = np.asarray(self.model.predict_proba(self.preprocess(X)))
        assert prediction.shape == (
            len(X),
            self.num_classes,
        ), "Unexpected FirePFN prediction shape."
        assert np.isfinite(prediction).all(), "FirePFN returned non-finite predictions."
        assert (prediction >= 0).all() and np.allclose(prediction.sum(axis=1), 1, atol=1e-5)
        return self._convert_proba_to_unified_form(prediction)

    def get_device(self):
        return self._fit_device

    def _get_default_resources(self):
        return torch.get_num_threads(), int(torch.cuda.is_available())

    def _more_tags(self):
        return {"can_refit_full": True}

    @classmethod
    def supported_problem_types(cls):
        return ["binary", "multiclass"]
