"""Standalone PyTorch multilayer perceptron baseline for tabular data."""

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler
from torch import nn

from tabbench_bio.models._tfm import torch_device
from tabbench_bio.models.baselines import normalize_categoricals

_ALLOWED_PARAMS = frozenset(
    {
        "num_layers",
        "hidden_size",
        "learning_rate",
        "dropout_prob",
        "num_epochs",
        "batch_size",
        "weight_decay",
    }
)


def _build_network(
    in_features: int,
    out_features: int,
    *,
    num_layers: int,
    hidden_size: int,
    dropout_prob: float,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = in_features
    for _ in range(num_layers):
        layers.append(nn.Linear(width, hidden_size))
        layers.append(nn.LayerNorm(hidden_size))
        layers.append(nn.SiLU())
        if dropout_prob > 0.0:
            layers.append(nn.Dropout(dropout_prob))
        width = hidden_size
    layers.append(nn.Linear(width, out_features))
    return nn.Sequential(*layers)


class TabularMLP:
    """Simple PyTorch MLP with train-only median imputation, scaling, AdamW, and cosine decay."""

    def __init__(
        self,
        task: str,
        *,
        num_cpus: int = 1,
        device: str = "cpu",
        random_state: int = 0,
        num_layers: int = 3,
        hidden_size: int = 128,
        learning_rate: float = 1e-3,
        dropout_prob: float = 0.1,
        num_epochs: int = 100,
        batch_size: int = 128,
        weight_decay: float = 1e-4,
    ) -> None:
        assert task in ("classification", "regression"), f"Unsupported task: {task}"
        assert num_layers >= 1, f"num_layers must be >= 1, got {num_layers}"
        assert hidden_size >= 1, f"hidden_size must be >= 1, got {hidden_size}"
        assert learning_rate > 0, f"learning_rate must be > 0, got {learning_rate}"
        assert 0.0 <= dropout_prob < 1.0, f"dropout_prob must be in [0, 1), got {dropout_prob}"
        assert num_epochs >= 1, f"num_epochs must be >= 1, got {num_epochs}"
        assert batch_size >= 1, f"batch_size must be >= 1, got {batch_size}"
        assert weight_decay >= 0.0, f"weight_decay must be >= 0, got {weight_decay}"

        self.task = task
        self.classification = task == "classification"
        self.num_cpus = num_cpus
        self.device = device
        self.random_state = random_state
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.dropout_prob = dropout_prob
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay

        self.fit_device_: str | None = None
        self._preprocessor: Pipeline | None = None
        self.network_: nn.Sequential | None = None
        self.classes_: np.ndarray | None = None
        self._target_mean: float | None = None
        self._target_std: float | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TabularMLP":
        fit_device = torch_device(self.device, self.num_cpus, "MLP")
        self.fit_device_ = fit_device
        dev = torch.device(fit_device)

        torch.manual_seed(self.random_state)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(self.random_state)

        self._preprocessor = Pipeline(
            [
                ("normalize", FunctionTransformer(normalize_categoricals, validate=False)),
                (
                    "encode",
                    ColumnTransformer(
                        [
                            (
                                "cat",
                                OrdinalEncoder(
                                    handle_unknown="use_encoded_value", unknown_value=np.nan
                                ),
                                make_column_selector(
                                    dtype_include=[
                                        "category",
                                        "object",
                                        "string",
                                        "bool",
                                        "boolean",
                                    ]
                                ),
                            )
                        ],
                        remainder="passthrough",
                    ),
                ),
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]
        )
        X_arr = np.asarray(self._preprocessor.fit_transform(X), dtype=np.float32)
        assert X_arr.ndim == 2 and X_arr.shape[0] == len(X) and X_arr.shape[1] >= 1

        if self.classification:
            y_arr = np.array(y, dtype=np.int64, copy=True)
            self.classes_ = np.unique(y_arr)
            assert len(self.classes_) >= 2, "MLP classification requires at least 2 classes"
            assert np.array_equal(self.classes_, np.arange(len(self.classes_))), (
                "MLP classification requires consecutive integer labels 0..K-1"
            )
            out_features = len(self.classes_)
            y_tensor = torch.from_numpy(y_arr).to(dev)
            loss_fn: nn.Module = nn.CrossEntropyLoss()
        else:
            raw_y = np.asarray(y, dtype=np.float64)
            assert np.isfinite(raw_y).all(), "Non-finite regression targets in MLP training split"
            self._target_mean = float(np.mean(raw_y))
            std = float(np.std(raw_y, ddof=1)) if len(raw_y) > 1 else 0.0
            self._target_std = std if std > 0.0 else 1.0
            y_arr = ((raw_y - self._target_mean) / self._target_std).astype(np.float32)
            out_features = 1
            y_tensor = torch.from_numpy(y_arr).unsqueeze(1).to(dev)
            loss_fn = nn.MSELoss()

        X_tensor = torch.from_numpy(X_arr).to(dev)
        self.network_ = _build_network(
            X_arr.shape[1],
            out_features,
            num_layers=self.num_layers,
            hidden_size=self.hidden_size,
            dropout_prob=self.dropout_prob,
        ).to(dev)

        optimizer = torch.optim.AdamW(
            self.network_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.num_epochs)
        generator = torch.Generator().manual_seed(self.random_state)

        n_samples = len(X_arr)
        batch_size = min(self.batch_size, n_samples)
        self.network_.train()
        for _ in range(self.num_epochs):
            perm = torch.randperm(n_samples, generator=generator).to(dev)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                output = self.network_(X_tensor[idx])
                loss = loss_fn(output, y_tensor[idx])
                loss.backward()
                optimizer.step()
            scheduler.step()

        self.network_.eval()
        return self

    def _forward(self, X: pd.DataFrame) -> torch.Tensor:
        assert self._preprocessor is not None and self.network_ is not None and self.fit_device_
        X_arr = np.asarray(self._preprocessor.transform(X), dtype=np.float32)
        dev = torch.device(self.fit_device_)
        self.network_.eval()
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(X_arr), self.batch_size):
                batch = torch.from_numpy(X_arr[start : start + self.batch_size]).to(dev)
                chunks.append(self.network_(batch).cpu())
        return torch.cat(chunks, dim=0)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.classification, "predict_proba is only available for classification"
        logits = self._forward(X)
        return torch.softmax(logits, dim=1).numpy()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.classification:
            assert self.classes_ is not None
            return self.classes_[self.predict_proba(X).argmax(axis=1)]
        assert self._target_mean is not None and self._target_std is not None, (
            "TabularMLP must be fitted before prediction"
        )
        preds = self._forward(X).squeeze(1).numpy().astype(np.float64)
        return preds * self._target_std + self._target_mean


def create_mlp(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> TabularMLP:
    unknown = set(params) - _ALLOWED_PARAMS
    assert not unknown, f"Unsupported MLP parameter(s): {sorted(unknown)}"
    return TabularMLP(
        task,
        num_cpus=num_cpus,
        device=device,
        random_state=random_state,
        **params,
    )
