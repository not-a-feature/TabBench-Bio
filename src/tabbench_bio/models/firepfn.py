"""Native estimator factory for FirePFN's public classification checkpoint."""

import os
from functools import cache
from pathlib import Path

from firepfn import FirePFNClassifier
from huggingface_hub import hf_hub_download

from tabbench_bio.io_utils import sha256_file
from tabbench_bio.models._tfm import torch_device

CHECKPOINT_REVISION = "c8316693a5d194eed061b16795769a60e4581ee7"
CHECKPOINT_SHA256 = "26bf4c1c167187a974bd1d32e22328b3d400a108912806bc0cd0bf4440727238"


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
) -> FirePFNClassifier:
    assert task == "classification", f"FirePFN supports classification only, got {task}"
    assert not params, f"FIREPFN does not accept parameters: {sorted(params)}"
    fit_device = torch_device(device, num_cpus, "FirePFN")
    return FirePFNClassifier(
        model_path=_checkpoint(),
        device=fit_device,
        n_estimators=2,
        max_features=200,
        feature_selection="f_classif_sub",
        max_context_rows=100_000,
        random_state=0,
    )
