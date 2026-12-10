"""Native estimator factories for Kumo Tabular Medium and Large (sdm 0.3.0, uncached sequential ICL)."""

import numpy as np
import sdm
import sdm.processing as sp
import torch
from huggingface_hub import hf_hub_download

from tabbench_bio.models._tfm import torch_device

CHECKPOINT_REVISION = "b2f5a9d6404e3574df6c30cc6ae66a30b8e4f06f"  # nvidia/Kumo-Tabular v1.0.1


class _KumoEstimator:
    def __init__(self, task: str, *, size: str, fit_device: str, random_state: int) -> None:
        assert size in ("medium", "large"), f"Unsupported Kumo size: {size}"
        self.task = task
        self.size = size
        self.regression = task == "regression"
        self.fit_device = fit_device
        self.random_state = random_state
        self.model = None
        self._stypes = None
        self._recipe = None
        self._x_context = None
        self._y_context = None
        self.classes_: np.ndarray | None = None

    def prepare(self) -> None:
        if self.model is not None:
            return
        self.model = sdm.models.KumoTabular(
            task=self.task, size=self.size, pretrained=False, device="meta"
        )
        checkpoint = hf_hub_download(
            repo_id="nvidia/Kumo-Tabular",
            filename=f"{self.size}/{'regressor' if self.regression else 'classifier'}.pt",
            revision=CHECKPOINT_REVISION,
        )
        self.model.models[self.task].load_state_dict(
            torch.load(checkpoint, map_location=self.fit_device, weights_only=True), assign=True
        )
        recipe = self.model.default_recipe()
        recipe.features = sp.Sequential(
            *(step for step in recipe.features if not isinstance(step, sp.SelectColumns))
        )
        self._recipe = recipe

    def fit(self, X, y):
        if not self.regression:
            self.classes_ = np.unique(y)
        self.prepare()
        self._stypes = sdm.infer_stypes(X)
        self._x_context = sdm.TableTensor.from_pandas(X, stypes=self._stypes, device="cpu")
        self._y_context = sdm.TableTensor.from_pandas(
            y.rename("target").to_frame(),
            stypes={"target": "numerical" if self.regression else "categorical"},
            device="cpu",
        )
        return self

    def _infer(self, X):
        assert (
            self.model is not None
            and self._stypes is not None
            and self._recipe is not None
            and self._x_context is not None
            and self._y_context is not None
        )
        x_context = self._x_context.to(self.fit_device)
        y_context = self._y_context.to(self.fit_device)
        x_query = sdm.TableTensor.from_pandas(X, stypes=self._stypes, device=self.fit_device)
        generator = torch.Generator(self.fit_device).manual_seed(self.random_state)
        with (
            torch.inference_mode(),
            torch.amp.autocast(
                "cuda", dtype=torch.float16, enabled=self.fit_device.startswith("cuda")
            ),
        ):
            return self.model(
                x_context=x_context,
                y_context=y_context,
                x_query=x_query,
                recipe=self._recipe,
                num_estimators=8,
                estimator_batch_size=1,
                generator=generator,
            )

    def predict(self, X):
        output = self._infer(X)
        if self.regression:
            return output.numerical.float().mean(dim=-1).cpu().numpy()
        assert self.classes_ is not None
        proba = self._ordered_proba(output)
        return self.classes_[proba.argmax(axis=1)]

    def predict_proba(self, X):
        assert not self.regression, "predict_proba is only available for classification"
        return self._ordered_proba(self._infer(X))

    def _ordered_proba(self, output):
        assert self.classes_ is not None
        columns = output.columns[sdm.Stype.numerical]
        order = [columns.index(str(c)) for c in self.classes_]
        return output.numerical[..., order].float().cpu().numpy()


def create_kumo_medium(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _KumoEstimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"KUMO-TABULAR-MEDIUM does not accept parameters: {sorted(params)}"
    fit_device = torch_device(device, num_cpus, "Kumo")
    return _KumoEstimator(task, size="medium", fit_device=fit_device, random_state=random_state)


def create_kumo_large(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _KumoEstimator:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"KUMO-TABULAR-LARGE does not accept parameters: {sorted(params)}"
    fit_device = torch_device(device, num_cpus, "Kumo")
    return _KumoEstimator(task, size="large", fit_device=fit_device, random_state=random_state)
