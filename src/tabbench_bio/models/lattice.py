"""Native estimator factory for the released Lattice checkpoints."""

from huggingface_hub import hf_hub_download
from lattice import LatticeClassifier, LatticeRegressor

from tabbench_bio.models._tfm import torch_device

CHECKPOINT_REPO = "hachure-ai/Lattice"
CHECKPOINT_REVISION = "38d704ff3495ed36d97a473f9f321a791f7d9eea"  # v1.0.1


def create_lattice(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
):
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"LATTICE does not accept parameters: {sorted(params)}"
    fit_device = torch_device(device, num_cpus, "LATTICE")
    regression = task == "regression"
    estimator = LatticeRegressor if regression else LatticeClassifier
    checkpoint = hf_hub_download(
        repo_id=CHECKPOINT_REPO,
        filename="reg.ckpt" if regression else "cls.ckpt",
        revision=CHECKPOINT_REVISION,
    )
    return estimator(
        model_size="default",
        model_path=checkpoint,
        device=fit_device,
        random_state=random_state,
    )
