"""EXAONE Tabular 1.5 Base with LG's task-specific checkpoints."""

import exaonetabular
from exaonetabular import EXAONETabularClassifier, EXAONETabularRegressor

from tabbench_bio.models._tfm import torch_device

CHECKPOINT_REVISION = "cc9242c2aaec27ebe0aea5cf6016260bd4e976a3"
CHECKPOINT_SHA256 = {
    "classification": "c99ca987325408e6723c004b808772861b804fe68ab74b356eb1959b365305ea",
    "regression": "cd15ab02de48ec26d33ba4ed50b970b01f95dd7ad3c90f755a093dc0ef7f7834",
}


def verify_environment() -> None:
    if exaonetabular.__version__ != "1.5.0":
        raise RuntimeError("EXAONE Tabular 1.5 requires the pinned exaone15 profile.")


def create_exaone_tabular_1_5(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
):
    assert task in CHECKPOINT_SHA256, f"Unsupported task: {task}"
    assert not params, f"EXAONE-TABULAR-1.5 does not accept parameters: {sorted(params)}"
    verify_environment()
    if device != "cuda":
        raise RuntimeError("EXAONE Tabular 1.5 requires a CUDA GPU.")
    fit_device = torch_device(device, num_cpus, "EXAONE Tabular 1.5")
    estimator = EXAONETabularClassifier if task == "classification" else EXAONETabularRegressor
    return estimator.from_pretrained(
        weights="hf://LG-AI-Research/EXAONE-Tabular",
        revision=CHECKPOINT_REVISION,
        expected_digest=CHECKPOINT_SHA256[task],
        device=fit_device,
        seed=random_state,
        preset="base",
        ensemble_count=32,
        n_groups=2,
        adaptive_ensemble=False,
        column_cap=500,
    )
