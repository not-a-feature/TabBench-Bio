"""Prior Labs' hosted TabPFN 4 model."""

import hashlib
import json
import os
import re
from pathlib import Path

import httpx
import numpy as np
import pyarrow as pa
from filelock import FileLock
from tabpfn_client import TabPFNClassifier, TabPFNRegressor

from tabbench_bio.io_utils import atomic_write_json
from tabbench_bio.models.external_service import ExternalServiceUnavailableError


def _update_table_digest(digest, frame):
    table = pa.Table.from_pandas(frame, preserve_index=False)
    digest.update(table.schema.remove_metadata().serialize())
    for batch in table.to_batches(max_chunksize=1024):
        digest.update(batch.serialize())


class _HostedTabPFN4:
    def __init__(self, task: str) -> None:
        self.task = task
        self.cache_dir = (
            os.environ["TABBENCH_TABPFN4_CACHE"] if "TABBENCH_TABPFN4_CACHE" in os.environ else None
        )
        self.reused_prediction = False
        self.classes_: np.ndarray | None = None

    def fit(self, X, y):
        self.train = X.reset_index(drop=True)
        self.target = y.reset_index(drop=True)
        if self.task == "classification":
            self.classes_ = np.unique(self.target)
        return self

    def _request(self, X):
        estimator_class = {
            "classification": TabPFNClassifier,
            "regression": TabPFNRegressor,
        }[self.task]
        try:
            estimator = estimator_class.create_default_for_version(
                "v4", n_estimators=4, random_state=0
            )
            estimator.fit(self.train, self.target)
            if self.task == "classification":
                values = np.asarray(estimator.predict_proba(X))
                return {"values": values.tolist(), "classes": estimator.classes_.tolist()}
            return {"values": np.asarray(estimator.predict(X)).tolist()}
        except httpx.TransportError as error:
            raise ExternalServiceUnavailableError("Could not reach the Prior Labs API") from error
        except Exception as error:
            # The SDK wraps response errors in RuntimeError, retaining the HTTP status.
            if re.search(r"HTTP (401|403|429|502|503|504)\b", str(error)):
                raise ExternalServiceUnavailableError(str(error)) from error
            raise

    def _predict(self, X):
        X = X.reset_index(drop=True)
        if self.cache_dir is None:
            return self._request(X)
        digest = hashlib.sha256(f"v4_default:client_0.11.2:4:0:{self.task}".encode())
        _update_table_digest(digest, self.train)
        _update_table_digest(digest, self.target.to_frame())
        _update_table_digest(digest, X)
        cache = Path(self.cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"{digest.hexdigest()}.json"
        with FileLock(path.with_suffix(".lock"), mode=0o600):
            if path.is_file():
                self.reused_prediction = True
                return json.loads(path.read_text(encoding="utf-8"))
            result = self._request(X)
            atomic_write_json(path, result)
            return result

    def predict_proba(self, X):
        assert self.task == "classification" and self.classes_ is not None
        result = self._predict(X)
        returned = np.asarray(result["classes"])
        values = np.asarray(result["values"], dtype=float)
        if np.array_equal(returned, self.classes_):
            return values
        assert len(returned) == len(self.classes_) and set(returned.tolist()) == set(
            self.classes_.tolist()
        ), f"TabPFN 4 API classes {returned.tolist()} do not match {self.classes_.tolist()}"
        order = [int(np.flatnonzero(returned == cls)[0]) for cls in self.classes_]
        return values[:, order]

    def predict(self, X):
        return np.asarray(self._predict(X)["values"])


def create_model(
    task: str,
    *,
    num_cpus: int,
    device: str,
    random_state: int,
    params: dict,
    time_limit: float | None,
) -> _HostedTabPFN4:
    assert task in ("classification", "regression"), f"Unsupported task: {task}"
    assert not params, f"TABPFN-V4-API does not accept parameters: {sorted(params)}"
    return _HostedTabPFN4(task)
