"""Native estimator factory for the released FTFM-1 classification ensemble."""

from ftfm import FTFMClassifier
from huggingface_hub import snapshot_download

from tabbench_bio.models._tfm import torch_device

CHECKPOINT_REVISION = "a8362b12392a80d2e4618e91e6ce02b0bed2781d"


def create_ftfm(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> FTFMClassifier:
    assert task == "classification", f"FTFM supports classification only, got {task}"
    assert not params, f"FTFM does not accept parameters: {sorted(params)}"
    fit_device = torch_device(device, num_cpus, "FTFM")
    checkpoint = snapshot_download(
        repo_id="josifgrabocka/ftfm",
        revision=CHECKPOINT_REVISION,
        allow_patterns=["config.json", "model.safetensors"],
    )
    return FTFMClassifier(
        n_estimators=8,
        random_state=random_state,
        device=fit_device,
        view_batch_size=1,
        model_path=checkpoint,
        allow_auto_download=False,
    )
