"""Prior Labs' hosted TabPFN 4 model."""

import hashlib
import json
import os
import re
import time
from pathlib import Path

import httpx
import numpy as np
import pyarrow as pa
from filelock import FileLock
from tabpfn_client import TabPFNClassifier, TabPFNRegressor
from tabpfn_client.client import ServiceClient
from tabpfn_client.config import CONNECTION_ERROR
from tabpfn_client.errors import (
    CappedRetryableServerError,
    EmptyResponseError,
    FitFailedError,
    FittedModelNotFoundError,
    PredictFailedError,
    PredictionGoneError,
    RetryableServerError,
    StreamedServerError,
)
from tabpfn_client.service_wrapper import UserAuthenticationClient

from tabbench_bio.io_utils import atomic_write_json
from tabbench_bio.models.external_service import (
    ExternalServiceUnavailableError,
    ModelLimitError,
)

_UNAVAILABLE_STATUS_CODES = frozenset({401, 403, 408, 429, 500, 502, 503, 504})
_UNAVAILABLE_ERRORS = (
    httpx.TransportError,
    TimeoutError,
    RetryableServerError,
    CappedRetryableServerError,
    EmptyResponseError,
    FitFailedError,
    PredictFailedError,
    FittedModelNotFoundError,
    PredictionGoneError,
)
_HTTP_UNAVAILABLE_RE = re.compile(
    r"(?:HTTP\s+|Download permanently failed:\s*)(401|403|408|429|500|502|503|504)\b"
)
_AUTH_OR_CONN_PATTERNS = (
    "no tabpfn access token",
    "access token",
    "email address is not verified",
    "could not connect",
)


_MODEL_LIMIT_PATTERNS = (
    "exceeds the maximum of",
    "exceeding the maximum of",
    "not even one test row fits in a predict call:",
)


def require_access_token() -> None:
    """Fail fast when no Prior Labs token is configured in process, env, or client cache."""
    if ServiceClient.get_access_token():
        return
    if "TABPFN_TOKEN" in os.environ and os.environ["TABPFN_TOKEN"].strip():
        return
    if UserAuthenticationClient.CACHED_TOKEN_FILE.is_file():
        return
    raise ExternalServiceUnavailableError(
        "No TabPFN access token configured; set TABPFN_TOKEN or authenticate tabpfn-client."
    )


def verify_environment() -> None:
    """Verify credentials before starting an uncached hosted TabPFN 4 run."""
    if "TABBENCH_TABPFN4_CACHE" not in os.environ:
        require_access_token()


def _translate_sdk_error(error: BaseException) -> BaseException:
    if isinstance(error, (ExternalServiceUnavailableError, ModelLimitError)):
        return error
    message = str(error)
    if isinstance(error, ValueError):
        if "classes supported by TabPFN" in message:
            return ModelLimitError(message, reason="class_limit")
        lower = message.lower()
        if any(pattern in lower for pattern in _MODEL_LIMIT_PATTERNS):
            return ModelLimitError(message, reason="model_limit")
        return error
    if isinstance(error, _UNAVAILABLE_ERRORS):
        return ExternalServiceUnavailableError(message)
    if isinstance(error, StreamedServerError):
        if error.status_code in _UNAVAILABLE_STATUS_CODES:
            return ExternalServiceUnavailableError(message)
        return error
    if isinstance(error, RuntimeError):
        lower = message.lower()
        if (
            error is CONNECTION_ERROR
            or message == str(CONNECTION_ERROR)
            or any(pattern in lower for pattern in _AUTH_OR_CONN_PATTERNS)
            or _HTTP_UNAVAILABLE_RE.search(message)
        ):
            return ExternalServiceUnavailableError(message)
    return error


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
        self._estimator = None
        self._api_train_time_s: float | None = None
        self._api_inference_time_s: float | None = None
        self._api_timings: dict | None = None

    def _build_estimator(self):
        estimator_class = {
            "classification": TabPFNClassifier,
            "regression": TabPFNRegressor,
        }[self.task]
        return estimator_class.create_default_for_version(
            "v4", n_estimators=4, random_state=0, ignore_pretraining_limits=True
        )

    def fit(self, X, y):
        self.train = X.reset_index(drop=True)
        self.target = y.reset_index(drop=True)
        if self.task == "classification":
            self.classes_ = np.unique(self.target)
        self._estimator = None
        self._api_train_time_s = None
        self._api_inference_time_s = None
        self._api_timings = None
        if self.cache_dir is None:
            require_access_token()
            try:
                estimator = self._build_estimator()
                t0 = time.perf_counter()
                estimator.fit(self.train, self.target)
                self._api_train_time_s = round(time.perf_counter() - t0, 3)
                self._estimator = estimator
                self._api_timings = estimator.get_timings()
            except Exception as error:
                translated = _translate_sdk_error(error)
                if translated is not error:
                    raise translated from error
                raise
        return self

    def get_fit_stats(self) -> dict:
        stats: dict = {}
        if self._api_train_time_s is not None:
            stats["train_time_s"] = self._api_train_time_s
        if self._api_inference_time_s is not None:
            stats["inference_time_s"] = self._api_inference_time_s
        if self._api_timings is not None:
            stats["api_timings"] = self._api_timings
        if self.reused_prediction:
            stats["reused_prediction"] = True
        return stats

    def _predict_live(self, X):
        assert self._estimator is not None
        try:
            if self.task == "classification":
                values = np.asarray(self._estimator.predict_proba(X))
                result = {"values": values.tolist(), "classes": self._estimator.classes_.tolist()}
            else:
                result = {"values": np.asarray(self._estimator.predict(X)).tolist()}
            self._api_timings = self._estimator.get_timings()
            return result
        except Exception as error:
            translated = _translate_sdk_error(error)
            if translated is not error:
                raise translated from error
            raise

    def _request_for_cache(self, X):
        require_access_token()
        try:
            estimator = self._build_estimator()
            t0 = time.perf_counter()
            estimator.fit(self.train, self.target)
            fit_time_s = round(time.perf_counter() - t0, 3)
            t1 = time.perf_counter()
            if self.task == "classification":
                values = np.asarray(estimator.predict_proba(X))
                inference_time_s = round(time.perf_counter() - t1, 3)
                result = {
                    "values": values.tolist(),
                    "classes": estimator.classes_.tolist(),
                    "train_time_s": fit_time_s,
                    "inference_time_s": inference_time_s,
                    "api_timings": estimator.get_timings(),
                }
            else:
                values = np.asarray(estimator.predict(X))
                inference_time_s = round(time.perf_counter() - t1, 3)
                result = {
                    "values": values.tolist(),
                    "train_time_s": fit_time_s,
                    "inference_time_s": inference_time_s,
                    "api_timings": estimator.get_timings(),
                }
            self._api_train_time_s = fit_time_s
            self._api_inference_time_s = inference_time_s
            self._api_timings = result["api_timings"]
            return result
        except Exception as error:
            translated = _translate_sdk_error(error)
            if translated is not error:
                raise translated from error
            raise

    def _predict(self, X):
        X = X.reset_index(drop=True)
        if self.cache_dir is None:
            return self._predict_live(X)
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
                result = json.loads(path.read_text(encoding="utf-8"))
                if "train_time_s" in result:
                    self._api_train_time_s = result["train_time_s"]
                if "inference_time_s" in result:
                    self._api_inference_time_s = result["inference_time_s"]
                if "api_timings" in result:
                    self._api_timings = result["api_timings"]
                return result
            result = self._request_for_cache(X)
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
