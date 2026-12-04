"""Native estimator factories for Kumo Tabular Medium and Large."""

import numpy as np
import sdm
import sdm.processing as sp
import torch
from huggingface_hub import hf_hub_download
from sdm.processing.execution import RecipeExecution

from tabbench_bio.models._tfm import torch_device

CHECKPOINT_REVISION = "bd7fa122b516c7355583873ffcf38f5e79403ebd"


class _KumoEstimator:
    def __init__(self, task: str, *, size: str, fit_device: str) -> None:
        self.task = task
        self.regression = task == "regression"
        self.size = size
        self.fit_device = fit_device
        self.model = None
        self._stypes = None
        self._recipe_execution = None
        self._contexts = None
        self._rng_state = None
        self.classes_: np.ndarray | None = None

    def fit(self, X, y):
        if not self.regression:
            self.classes_ = np.unique(y)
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
        self._stypes = sdm.infer_stypes(X, _low_cardinality="infer")
        x = sdm.TableTensor.from_pandas(X, stypes=self._stypes, device=self.fit_device)
        target = sdm.TableTensor.from_pandas(
            y.rename("target").to_frame(),
            stypes={"target": "numerical" if self.regression else "categorical"},
            device=self.fit_device,
        )
        recipe = self.model.default_recipe()
        recipe.features = sp.Sequential(
            *(step for step in recipe.features if not isinstance(step, sp.SelectColumns))
        )
        self._recipe_execution = RecipeExecution(recipe)
        generator = torch.Generator(self.fit_device).manual_seed(42)
        with torch.inference_mode():
            contexts = self._recipe_execution.fit_transform(
                x=x,
                y=target,
                related_tables=None,
                num_members=8,
                generator=generator,
            )
        self._contexts = tuple(
            context._replace(x=context.x.cpu(), y=context.y.cpu()) for context in contexts
        )
        self._rng_state = generator.get_state()
        return self

    def _infer(self, X):
        x = sdm.TableTensor.from_pandas(X, stypes=self._stypes, device=self.fit_device)
        with torch.inference_mode():
            queries = self._recipe_execution.transform(x=x, related_tables=None)
            generator = torch.Generator(self.fit_device).set_state(self._rng_state)
            outputs = []
            for context, query in zip(self._contexts, queries, strict=True):
                context = context._replace(
                    x=context.x.to(self.fit_device), y=context.y.to(self.fit_device)
                )
                with torch.autocast(
                    "cuda", dtype=torch.float16, enabled=self.fit_device.startswith("cuda")
                ):
                    outputs += self.model._forward_members(
                        contexts=[context],
                        queries=[query],
                        estimator_batch_size=None,
                        generator=generator,
                    )
            if self.regression:
                outputs = list(self._recipe_execution.inverse_transform_target(outputs))
            return self._recipe_execution.transform_output(outputs)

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
    return _KumoEstimator(task, size="medium", fit_device=fit_device)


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
    return _KumoEstimator(task, size="large", fit_device=fit_device)
