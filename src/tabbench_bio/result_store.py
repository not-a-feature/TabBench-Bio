"""Transactional benchmark result bundles.

Each physical writer host owns one SQLite bundle.  Bundles are consolidated into a
read-only canonical database for aggregation and publication; no database is written by
multiple hosts.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import socket
import sqlite3
import stat
import tempfile
import uuid
import zlib
from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import pandas as pd
from filelock import SoftFileLock

from tabbench_bio.config import load_config
from tabbench_bio.io_utils import (
    RESULT_BLOB_ENCODING,
    decode_result_blob,
    pack_attempt_record,
    read_result_blob,
    result_blob_digest,
    sha256_file,
    unpack_attempt_record,
)
from tabbench_bio.logging_utils import log_has_memory_failure
from tabbench_bio.split_manifest import (
    consistent_truth_hashes,
    load_manifest,
    split_versions,
    validate_truth,
)

SCHEMA_VERSION = 4
CANONICAL_FILENAME = "results.sqlite"
WRITER_DIRECTORY = "writers"
SNAPSHOT_DIRECTORY = "snapshots"
TERMINAL_STATES = ("pass", "skip", "fail")
_UNIT_KEY = ("cell", "seed", "dataset", "model")
_ARTIFACT_KINDS = ("prediction", "probability", "ground_truth")
_RUNTIME_CONFIG_KEYS = frozenset(
    {
        "output_dir",
        "cache_dir",
        "dataset_names_classification",
        "dataset_names_regression",
    }
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _safe_writer_id(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")
    assert safe, f"Invalid writer id: {value!r}"
    return safe


@cache
def _hostname() -> str:
    return socket.getfqdn()


def writer_id() -> str:
    """Return the explicit writer id, or the current physical host name."""
    value = os.environ["TABBENCH_WRITER_ID"] if "TABBENCH_WRITER_ID" in os.environ else _hostname()
    return _safe_writer_id(value)


def _read_writer_filter(own_writer: str) -> frozenset[str] | None:
    """Return allowed writer bundle stems from ``TABBENCH_READ_WRITERS``, or ``None`` for all."""
    if "TABBENCH_READ_WRITERS" not in os.environ:
        return None
    raw = os.environ["TABBENCH_READ_WRITERS"]
    allowed = {_safe_writer_id(part.strip()) for part in raw.split(",") if part.strip()}
    allowed.add(own_writer)
    return frozenset(allowed)


def result_location(output_dir: str | os.PathLike[str]) -> tuple[Path, str]:
    """Return ``(result root, cell name)`` for a pipeline output directory."""
    output = Path(output_dir).resolve()
    if output.name.startswith("cap_"):
        return output.parent, output.name
    return output, "run"


def _normalise_config(config: dict) -> dict:
    return {key: value for key, value in config.items() if key not in _RUNTIME_CONFIG_KEYS}


def _frame_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO(newline="")
    frame.to_csv(buffer, index=True, lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


def _bytes_frame(payload: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(payload), index_col=0)


@contextmanager
def _connect(path: Path, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
    if read_only:
        assert path.is_file(), path
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    # Some shared filesystems provide only node-local POSIX locks. Protect live
    # bundles with an atomic filesystem marker; published snapshots need no marker.
    lock = (
        SoftFileLock(str(path) + ".lock", timeout=60)
        if path.parent.name == WRITER_DIRECTORY
        else nullcontext()
    )
    with lock:
        if read_only:
            uri_path = path.absolute().as_posix()
            if uri_path.startswith("//?/UNC/"):
                uri_path = "//" + uri_path[8:]
            elif uri_path.startswith("//?/"):
                uri_path = uri_path[4:]
            connection = sqlite3.connect(Path(uri_path).as_uri() + "?mode=ro", uri=True, timeout=60)
        else:
            connection = sqlite3.connect(path, timeout=60)
        with closing(connection):
            if read_only:
                connection.execute("PRAGMA query_only=ON")
            else:
                connection.execute("PRAGMA journal_mode=DELETE")
                connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=60000")
            yield connection


def _result_metadata(connection: sqlite3.Connection, path: Path) -> dict[str, str]:
    metadata = dict(connection.execute("SELECT key, value FROM metadata"))
    version = int(metadata["schema_version"])
    assert version == SCHEMA_VERSION, (
        f"Unsupported result schema {version} in {path}; expected {SCHEMA_VERSION}"
    )
    return metadata


def _initialise(connection: sqlite3.Connection, *, experiment_id: str, bundle_writer: str) -> None:
    for statement in """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS cells (
            cell TEXT PRIMARY KEY,
            config_json TEXT NOT NULL,
            config_hash TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS blobs (
            hash TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            encoding TEXT NOT NULL,
            uncompressed_bytes INTEGER NOT NULL,
            payload BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS attempts (
            attempt_id TEXT PRIMARY KEY,
            cell TEXT NOT NULL REFERENCES cells(cell),
            seed INTEGER NOT NULL,
            dataset TEXT NOT NULL,
            model TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('pass', 'skip', 'fail')),
            reason TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            record_json TEXT NOT NULL,
            prediction_hash TEXT REFERENCES blobs(hash),
            probability_hash TEXT REFERENCES blobs(hash),
            ground_truth_hash TEXT REFERENCES blobs(hash),
            record_zlib BLOB NOT NULL CHECK(typeof(record_zlib) = 'blob')
        );
        CREATE INDEX IF NOT EXISTS attempts_unit
            ON attempts(cell, seed, dataset, model, timestamp, attempt_id);
        """.split(";"):
        if statement.strip():
            connection.execute(statement)
    expected = {
        "schema_version": str(SCHEMA_VERSION),
        "experiment_id": experiment_id,
        "writer_id": bundle_writer,
    }
    existing = dict(connection.execute("SELECT key, value FROM metadata"))
    for key, value in expected.items():
        if key in existing:
            assert existing[key] == value, (key, existing[key], value)
        else:
            connection.execute("INSERT INTO metadata(key, value) VALUES (?, ?)", (key, value))
    if "created_utc" not in existing:
        connection.execute(
            "INSERT INTO metadata(key, value) VALUES (?, ?)", ("created_utc", _utc_now())
        )
    if "host" not in existing:
        connection.execute("INSERT INTO metadata(key, value) VALUES (?, ?)", ("host", _hostname()))
    if "platform" not in existing:
        connection.execute(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            ("platform", platform.platform()),
        )


def _ensure_writer(path: Path, *, experiment_id: str, bundle_writer: str) -> None:
    """Publish a complete writer database without replacing a concurrent writer."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".initialise-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with _connect(temporary) as connection:
            connection.execute("BEGIN IMMEDIATE")
            _initialise(connection, experiment_id=experiment_id, bundle_writer=bundle_writer)
            connection.commit()
        try:
            os.link(temporary, path)
        except FileExistsError:
            # Another process published this writer while our database was initialising.
            pass


def _register_cell(connection: sqlite3.Connection, cell: str, config: dict) -> None:
    config_json = _canonical_json(_normalise_config(config))
    config_hash = _sha256(config_json.encode("utf-8"))
    connection.execute(
        "INSERT OR IGNORE INTO cells(cell, config_json, config_hash) VALUES (?, ?, ?)",
        (cell, config_json, config_hash),
    )
    existing = connection.execute(
        "SELECT config_json, config_hash FROM cells WHERE cell = ?", (cell,)
    ).fetchone()
    assert existing == (config_json, config_hash), f"Configuration drift for result cell {cell}"


def _insert_blob(connection: sqlite3.Connection, kind: str, payload: bytes | None) -> str | None:
    if payload is None:
        return None
    assert kind in _ARTIFACT_KINDS, kind
    digest = result_blob_digest(payload)
    compressed = zlib.compress(payload, level=6)
    inserted = connection.execute(
        "INSERT OR IGNORE INTO blobs(hash, kind, encoding, uncompressed_bytes, payload) "
        "VALUES (?, ?, ?, ?, ?)",
        (digest, kind, RESULT_BLOB_ENCODING, len(payload), compressed),
    )
    if not inserted.rowcount:
        assert read_result_blob(connection, digest) == payload, digest
    return digest


def _validate_frozen_splits(connection: sqlite3.Connection, manifest: dict | None) -> None:
    if manifest is None:
        return
    split_checksums = {}
    for seed, dataset, digest in connection.execute(
        "SELECT DISTINCT seed, dataset, ground_truth_hash FROM attempts "
        "WHERE ground_truth_hash IS NOT NULL"
    ):
        if digest not in split_checksums:
            split_checksums[digest] = _sha256(read_result_blob(connection, digest))
        validate_truth(manifest, seed, dataset, split_checksums[digest])


@dataclass(frozen=True)
class StoredAttempt:
    attempt_id: str
    cell: str
    seed: int
    dataset: str
    model: str
    status: str
    reason: str
    timestamp: str
    record: dict
    prediction_hash: str | None
    probability_hash: str | None
    ground_truth_hash: str | None

    @property
    def key(self) -> tuple[str, int, str, str]:
        return self.cell, self.seed, self.dataset, self.model

    @property
    def artifact_hashes(self) -> tuple[str | None, ...]:
        return (
            self.prediction_hash,
            self.probability_hash,
            self.ground_truth_hash,
        )


def _attempt_from_row(row: tuple) -> StoredAttempt:
    return StoredAttempt(
        attempt_id=row[0],
        cell=row[1],
        seed=int(row[2]),
        dataset=row[3],
        model=row[4],
        status=row[5],
        reason=row[6],
        timestamp=row[7],
        record=json.loads(unpack_attempt_record(row[12])),
        prediction_hash=row[9],
        probability_hash=row[10],
        ground_truth_hash=row[11],
    )


_ATTEMPT_SELECT = (
    "SELECT attempt_id, cell, seed, dataset, model, status, reason, timestamp, record_json, "
    "prediction_hash, probability_hash, ground_truth_hash, record_zlib "
    "FROM attempts"
)
_ATTEMPT_PLACEHOLDERS = "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"


class ResultRepository:
    """Read all available bundles and write to this host's bundle."""

    def __init__(self, output_dir: str | os.PathLike[str], config: dict):
        self.root, self.cell = result_location(output_dir)
        self.experiment_id = self.root.name
        self.writer = writer_id()
        self.writer_path = self.root / WRITER_DIRECTORY / f"{self.writer}.sqlite"
        self.cell_filter = self.cell
        output_path = Path(output_dir).resolve()
        bundle_paths = self.bundle_paths()
        legacy_exists = next(output_path.glob("seed_*/stats/*.json"), None) is not None
        cell_registered = False
        for bundle_path in bundle_paths:
            with _connect(bundle_path, read_only=True) as connection:
                cells_ready = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'cells'"
                ).fetchone()
                if cells_ready is None:
                    assert bundle_path == self.writer_path, bundle_path
                    continue
                cell_registered = (
                    connection.execute(
                        "SELECT 1 FROM cells WHERE cell = ?", (self.cell,)
                    ).fetchone()
                    is not None
                )
            if cell_registered:
                break
        assert cell_registered or not legacy_exists, (
            f"Legacy result files under {output_path} have not been imported into the "
            f"result database. "
            f"Run `tabbench-bio results import-legacy --results-dir {self.root}` before "
            f"starting database writers."
        )
        config_path = output_path / "config.json"
        if config_path.is_file():
            self.cell_config = json.loads(config_path.read_text(encoding="utf-8"))
            if "model_tuning" in config:
                # Freeze resolved grids rather than a mutable external roster path.
                self.cell_config = load_config(str(config_path))
        else:
            self.cell_config = json.loads(json.dumps(config))
        if "models" in config and "DUMMY" in config["models"]:
            self.cell_config["models"] = list(dict.fromkeys(["DUMMY", *self.cell_config["models"]]))
        self.root.mkdir(parents=True, exist_ok=True)
        _ensure_writer(
            self.writer_path, experiment_id=self.experiment_id, bundle_writer=self.writer
        )
        with _connect(self.writer_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            _initialise(connection, experiment_id=self.experiment_id, bundle_writer=self.writer)
            _register_cell(connection, self.cell, self.cell_config)
            connection.commit()
        self._attempts: dict[tuple[str, int, str, str], list[StoredAttempt]] = {}
        self._blob_sources: dict[str, Path] = {}
        self.reload()

    @classmethod
    def from_root(
        cls, results_root: str | os.PathLike[str], *, cell: str | None = None
    ) -> ResultRepository:
        """Open an experiment root without creating a writer bundle.

        Supplying a cell avoids loading unrelated attempts from a grid experiment.
        """
        repository = cls.__new__(cls)
        repository.root = Path(results_root).resolve()
        repository.cell = "run" if cell is None else cell
        repository.cell_filter = cell
        repository.experiment_id = repository.root.name
        repository.writer = writer_id()
        repository.writer_path = repository.root / WRITER_DIRECTORY / f"{repository.writer}.sqlite"
        repository.cell_config = None
        repository._attempts = {}
        repository._blob_sources = {}
        repository.reload()
        return repository

    def bundle_paths(self) -> list[Path]:
        """Return the canonical and live writer bundles currently in scope."""
        paths = []
        canonical = self.root / CANONICAL_FILENAME
        if canonical.is_file():
            paths.append(canonical)
        writers = self.root / WRITER_DIRECTORY
        if writers.is_dir():
            allowed = _read_writer_filter(self.writer)
            for candidate in sorted(writers.glob("*.sqlite")):
                if allowed is None or candidate.stem in allowed:
                    paths.append(candidate)
        return paths

    def reload(self) -> None:
        self.split_manifest = load_manifest(self.root)
        self.split_manifest_sha256 = (
            None
            if self.split_manifest is None
            else _sha256(_canonical_json(self.split_manifest).encode())
        )
        attempts_by_id: dict[str, StoredAttempt] = {}
        blob_sources: dict[str, Path] = {}
        split_checksums: dict[str, str] = {}
        for path in self.bundle_paths():
            with _connect(path, read_only=True) as connection:
                metadata = _result_metadata(connection, path)
                assert metadata["experiment_id"] == self.experiment_id, path
                query = _ATTEMPT_SELECT
                parameters: tuple = ()
                if self.cell_filter is not None:
                    query += " WHERE cell = ?"
                    parameters = (self.cell_filter,)
                for row in connection.execute(query, parameters):
                    attempt = _attempt_from_row(row)
                    if self.split_manifest is not None and attempt.ground_truth_hash is not None:
                        digest = attempt.ground_truth_hash
                        if digest not in split_checksums:
                            split_checksums[digest] = _sha256(read_result_blob(connection, digest))
                        validate_truth(
                            self.split_manifest,
                            attempt.seed,
                            attempt.dataset,
                            split_checksums[digest],
                        )
                    if attempt.attempt_id in attempts_by_id:
                        assert attempts_by_id[attempt.attempt_id] == attempt
                    else:
                        attempts_by_id[attempt.attempt_id] = attempt
                    for digest in attempt.artifact_hashes:
                        if digest is not None:
                            blob_sources.setdefault(digest, path)
        grouped: dict[tuple[str, int, str, str], list[StoredAttempt]] = {}
        for attempt in attempts_by_id.values():
            grouped.setdefault(attempt.key, []).append(attempt)
        for attempts in grouped.values():
            attempts.sort(key=lambda attempt: (attempt.timestamp, attempt.attempt_id))
            passes = [attempt for attempt in attempts if attempt.status == "pass"]
            if passes:
                hashes = {attempt.artifact_hashes for attempt in passes}
                assert len(hashes) == 1, f"Divergent passing results for {passes[0].key}: {hashes}"
        self._attempts = grouped
        self._blob_sources = blob_sources

    def current(
        self, seed: int, dataset: str, model: str, *, cell: str | None = None
    ) -> StoredAttempt | None:
        key = (self.cell if cell is None else cell, int(seed), dataset, model)
        attempts = self._attempts[key] if key in self._attempts else []
        exclusions = [
            attempt
            for attempt in attempts
            if attempt.status == "skip"
            and attempt.reason in {"benchmark_exclusion", "dummy_unavailable"}
        ]
        if exclusions:
            return exclusions[-1]
        passes = [attempt for attempt in attempts if attempt.status == "pass"]
        return passes[-1] if passes else (attempts[-1] if attempts else None)

    def attempts(self, *, cell: str | None = None) -> list[StoredAttempt]:
        selected = []
        for attempts in self._attempts.values():
            selected.extend(attempt for attempt in attempts if cell is None or attempt.cell == cell)
        return sorted(selected, key=lambda attempt: (*attempt.key, attempt.timestamp))

    def current_attempts(self, *, cell: str | None = None) -> list[StoredAttempt]:
        current = []
        for key in sorted(self._attempts):
            if cell is not None and key[0] != cell:
                continue
            attempt = self.current(key[1], key[2], key[3], cell=key[0])
            assert attempt is not None
            current.append(attempt)
        return current

    def current_frame(self, *, cell: str | None = None) -> pd.DataFrame:
        rows = []
        for attempt in self.current_attempts(cell=cell):
            row = dict(attempt.record)
            row.update(
                {
                    "cell": attempt.cell,
                    "seed": attempt.seed,
                    "dataset": attempt.dataset,
                    "model": attempt.model,
                    "status": attempt.status,
                    "reason": attempt.reason,
                    "attempt_id": attempt.attempt_id,
                }
            )
            rows.append(row)
        return pd.DataFrame(rows)

    def _blob(self, digest: str) -> bytes:
        path = self._blob_sources[digest]
        with _connect(path, read_only=True) as connection:
            return read_result_blob(connection, digest)

    def dataframe(self, attempt: StoredAttempt, kind: str) -> pd.DataFrame | None:
        assert kind in {"prediction", "probability", "ground_truth"}, kind
        digest = getattr(attempt, f"{kind}_hash")
        return None if digest is None else _bytes_frame(self._blob(digest))

    def write(
        self,
        record: dict,
        *,
        seed: int,
        prediction: pd.DataFrame | pd.Series | None = None,
        probability: pd.DataFrame | None = None,
        ground_truth: pd.DataFrame | None = None,
    ) -> StoredAttempt:
        assert record["status"] in TERMINAL_STATES, record["status"]
        assert record["dataset"] and record["model"]
        if record["status"] == "pass":
            assert prediction is not None and ground_truth is not None
            if isinstance(prediction, pd.Series):
                assert prediction.name == "target", prediction.name
                prediction = prediction.to_frame()
            assert "target" in prediction and "target" in ground_truth
            assert prediction.index.equals(ground_truth.index), (
                record["dataset"],
                record["model"],
            )
            if probability is not None:
                assert probability.index.equals(ground_truth.index), (
                    record["dataset"],
                    record["model"],
                )
            cell_config = self.cell_config
            classification = (
                record["task_type"] == "classification" if "task_type" in record else False
            )
            if "task_type" not in record and "datasets_classification" in cell_config:
                dataset_name = record["dataset"].rsplit("_", 1)[0]
                configured = cell_config["datasets_classification"]
                classification = configured is not None and dataset_name in set(configured)
            if classification:
                assert probability is not None, (
                    f"Passing classification unit lacks probabilities: "
                    f"{record['dataset']}/{record['model']}"
                )
        timestamp = record["timestamp"] if "timestamp" in record else _utc_now()
        payload = dict(record)
        payload["timestamp"] = timestamp
        payload["writer_id"] = self.writer
        payload["host"] = _hostname()
        if self.split_manifest is not None:
            payload["split_manifest_sha256"] = self.split_manifest_sha256
            payload["split_versions"] = split_versions()
        stable = {
            key: value
            for key, value in payload.items()
            if key not in {"timestamp", "writer_id", "host"}
        }
        prior = self.current(seed, payload["dataset"], payload["model"])
        if prior is not None and prior.status != "pass" and payload["status"] != "pass":
            prior_stable = {
                key: value
                for key, value in prior.record.items()
                if key not in {"timestamp", "writer_id", "host"}
            }
            if prior_stable == stable:
                return prior

        attempt_id = uuid.uuid4().hex
        if self.split_manifest is not None and ground_truth is not None:
            validate_truth(
                self.split_manifest, seed, payload["dataset"], _sha256(_frame_bytes(ground_truth))
            )
        with _connect(self.writer_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            _initialise(connection, experiment_id=self.experiment_id, bundle_writer=self.writer)
            _register_cell(connection, self.cell, self.cell_config)
            hashes = {
                "prediction": _insert_blob(
                    connection,
                    "prediction",
                    None if prediction is None else _frame_bytes(prediction),
                ),
                "probability": _insert_blob(
                    connection,
                    "probability",
                    None if probability is None else _frame_bytes(probability),
                ),
                "ground_truth": _insert_blob(
                    connection,
                    "ground_truth",
                    None if ground_truth is None else _frame_bytes(ground_truth),
                ),
            }
            if payload["status"] == "pass":
                unit_key = (self.cell, int(seed), payload["dataset"], payload["model"])
                existing_attempts = self._attempts[unit_key] if unit_key in self._attempts else []
                existing_passes = [
                    attempt for attempt in existing_attempts if attempt.status == "pass"
                ]
                artifact_hashes = (
                    hashes["prediction"],
                    hashes["probability"],
                    hashes["ground_truth"],
                )
                assert all(
                    attempt.artifact_hashes == artifact_hashes for attempt in existing_passes
                ), (
                    f"Divergent passing results for {(self.cell, seed, payload['dataset'], payload['model'])}"
                )
            summary, compressed_record = pack_attempt_record(_canonical_json(payload))
            connection.execute(
                "INSERT INTO attempts VALUES " + _ATTEMPT_PLACEHOLDERS,
                (
                    attempt_id,
                    self.cell,
                    int(seed),
                    payload["dataset"],
                    payload["model"],
                    payload["status"],
                    payload["reason"] if "reason" in payload else "",
                    timestamp,
                    summary,
                    hashes["prediction"],
                    hashes["probability"],
                    hashes["ground_truth"],
                    compressed_record,
                ),
            )
            connection.commit()
        stored = StoredAttempt(
            attempt_id=attempt_id,
            cell=self.cell,
            seed=int(seed),
            dataset=payload["dataset"],
            model=payload["model"],
            status=payload["status"],
            reason=payload["reason"] if "reason" in payload else "",
            timestamp=timestamp,
            record=payload,
            prediction_hash=hashes["prediction"],
            probability_hash=hashes["probability"],
            ground_truth_hash=hashes["ground_truth"],
        )
        attempts = self._attempts.setdefault(stored.key, [])
        attempts.append(stored)
        attempts.sort(key=lambda attempt: (attempt.timestamp, attempt.attempt_id))
        for digest in hashes.values():
            if digest is not None:
                self._blob_sources[digest] = self.writer_path
        return stored


def snapshot_database(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> Path:
    """Create and atomically install a consistent SQLite backup."""
    source_path = Path(source).resolve()
    destination_path = Path(destination).resolve()
    assert source_path.is_file(), source_path
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination_path.parent, prefix=f".{destination_path.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with (
            _connect(source_path, read_only=True) as source_connection,
            closing(sqlite3.connect(temporary)) as destination_connection,
        ):
            source_connection.backup(destination_connection)
        with _connect(temporary, read_only=True) as connection:
            assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        temporary.chmod(stat.S_IMODE(source_path.stat().st_mode) | stat.S_IRGRP)
        os.replace(temporary, destination_path)
    finally:
        temporary.unlink(missing_ok=True)
    return destination_path


def snapshot_writers(
    results_root: str | os.PathLike[str], *, exclude_writers: tuple[str, ...] = ()
) -> Path:
    """Snapshot every live writer bundle and publish one checksum manifest."""
    root = Path(results_root).resolve()
    excluded = {_safe_writer_id(value) for value in exclude_writers}
    writers = [
        path
        for path in sorted((root / WRITER_DIRECTORY).glob("*.sqlite"))
        if path.stem not in excluded
    ]
    assert writers, f"No writer bundles found under {root / WRITER_DIRECTORY}"
    for source in writers:
        with _connect(source, read_only=True) as connection:
            _result_metadata(connection, source)
    snapshot_dir = root / SNAPSHOT_DIRECTORY
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for source in writers:
        destination = snapshot_database(source, snapshot_dir / source.name)
        entries.append(
            {
                "file": destination.name,
                "bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
            }
        )
    included = {entry["file"] for entry in entries}
    for stale in snapshot_dir.glob("*.sqlite"):
        if stale.name not in included:
            stale.unlink()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": root.name,
        "created_utc": _utc_now(),
        "bundles": entries,
    }
    destination = snapshot_dir / "manifest.json"
    descriptor, temporary_name = tempfile.mkstemp(
        dir=snapshot_dir, prefix=".manifest.", suffix=".tmp"
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(temporary_name, 0o640)
    os.replace(temporary_name, destination)
    return destination


def install_snapshots(
    results_root: str | os.PathLike[str], snapshot_dir: str | os.PathLike[str]
) -> list[Path]:
    """Validate transferred snapshots and atomically install them as writer bundles."""
    root = Path(results_root).resolve()
    source_dir = Path(snapshot_dir).resolve()
    manifest = json.loads((source_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["experiment_id"] == root.name
    filenames = [entry["file"] for entry in manifest["bundles"]]
    assert len(filenames) == len(set(filenames)), "Snapshot manifest repeats a bundle"
    split_manifest = load_manifest(root)
    verified = []
    for entry in manifest["bundles"]:
        assert Path(entry["file"]).name == entry["file"], entry["file"]
        source = source_dir / entry["file"]
        assert source.stat().st_size == entry["bytes"], source
        assert sha256_file(source) == entry["sha256"], source
        with _connect(source, read_only=True) as connection:
            assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            metadata = _result_metadata(connection, source)
            assert metadata["experiment_id"] == root.name
            _validate_frozen_splits(connection, split_manifest)
        destination = root / WRITER_DIRECTORY / source.name
        if destination.is_file():
            with _connect(destination, read_only=True) as existing_connection:
                existing_ids = {
                    row[0] for row in existing_connection.execute("SELECT attempt_id FROM attempts")
                }
            with _connect(source, read_only=True) as incoming_connection:
                incoming_ids = {
                    row[0] for row in incoming_connection.execute("SELECT attempt_id FROM attempts")
                }
            assert existing_ids.issubset(incoming_ids), (
                f"Incoming snapshot would discard {len(existing_ids - incoming_ids)} attempt(s) "
                f"from {destination.name}; transfer a newer append-only snapshot."
            )
        verified.append((source, destination))
    return [snapshot_database(source, destination) for source, destination in verified]


def _merge_cell_config(existing: dict, incoming: dict, cell: str) -> dict:
    dataset_keys = {"datasets_classification", "datasets_regression"}
    roster_keys = {"models", "model_limits", "model_overrides", "model_tuning"} | dataset_keys
    left, right = _normalise_config(existing), _normalise_config(incoming)
    tuning_present = "model_tuning" in left or "model_tuning" in right
    left.setdefault("model_tuning", {})
    right.setdefault("model_tuning", {})
    differences = {
        key
        for key in (left.keys() | right.keys()) - roster_keys
        if key not in left or key not in right or left[key] != right[key]
    }
    assert not differences, f"Incompatible configuration for {cell}: {sorted(differences)}"
    shared_models = set(left["models"]) & set(right["models"])
    merged = dict(left)
    merged["models"] = list(dict.fromkeys([*left["models"], *right["models"]]))
    for key in dataset_keys & (left.keys() | right.keys()):
        assert key in left and key in right, f"Missing {key} for {cell}"
        if left[key] != right[key]:
            assert isinstance(left[key], list) and isinstance(right[key], list), (
                f"Resolve {key} to explicit dataset lists before merging {cell}"
            )
            merged[key] = list(dict.fromkeys([*left[key], *right[key]]))
    if dataset_keys <= merged.keys() and all(isinstance(merged[k], list) for k in dataset_keys):
        assert not set(merged["datasets_classification"]) & set(merged["datasets_regression"]), (
            f"Dataset task types conflict for {cell}"
        )
    for key in ("model_limits", "model_overrides", "model_tuning"):
        for model in shared_models | (left[key].keys() & right[key].keys()):
            assert (model in left[key]) == (model in right[key]), (
                f"Incompatible {key} for {cell}/{model}"
            )
            if model in left[key]:
                assert left[key][model] == right[key][model], (
                    f"Incompatible {key} for {cell}/{model}"
                )
        merged[key] = {**left[key], **right[key]}
    if not tuning_present:
        del merged["model_tuning"]
    return merged


def _copy_database_rows(
    source: Path, destination: sqlite3.Connection, *, merge_models: bool = False
) -> None:
    with _connect(source, read_only=True) as connection:
        metadata = _result_metadata(connection, source)
        destination_metadata = dict(destination.execute("SELECT key, value FROM metadata"))
        if not merge_models:
            assert metadata["experiment_id"] == destination_metadata["experiment_id"], source
        else:
            assert not connection.execute("PRAGMA foreign_key_check").fetchall(), source
        for cell, config_json, config_hash in connection.execute(
            "SELECT cell, config_json, config_hash FROM cells"
        ):
            existing = destination.execute(
                "SELECT config_json, config_hash FROM cells WHERE cell = ?", (cell,)
            ).fetchone()
            if merge_models:
                assert _sha256(config_json.encode("utf-8")) == config_hash, (source, cell)
                if existing is not None:
                    merged = _merge_cell_config(
                        json.loads(existing[0]), json.loads(config_json), cell
                    )
                    config_json = _canonical_json(merged)
                    config_hash = _sha256(config_json.encode("utf-8"))
                    destination.execute(
                        "UPDATE cells SET config_json = ?, config_hash = ? WHERE cell = ?",
                        (config_json, config_hash, cell),
                    )
            else:
                assert existing is None or existing == (config_json, config_hash), (
                    source,
                    cell,
                    existing,
                    config_hash,
                )
            destination.execute(
                "INSERT OR IGNORE INTO cells VALUES (?, ?, ?)", (cell, config_json, config_hash)
            )
        for row in connection.execute(
            "SELECT hash, kind, encoding, uncompressed_bytes, payload FROM blobs"
        ):
            assert row[2] == RESULT_BLOB_ENCODING, (source, row[2])
            existing = destination.execute(
                "SELECT hash, kind, encoding, uncompressed_bytes, payload "
                "FROM blobs WHERE hash = ?",
                (row[0],),
            ).fetchone()
            if merge_models or existing is not None:
                payload = decode_result_blob(row[2], row[3], row[4], row[0])
            if existing is not None:
                existing_payload = decode_result_blob(existing[2], existing[3], existing[4], row[0])
                assert payload == existing_payload, (source, row[0])
            destination.execute("INSERT OR IGNORE INTO blobs VALUES (?, ?, ?, ?, ?)", row)
        for row in connection.execute(_ATTEMPT_SELECT):
            existing = destination.execute(
                _ATTEMPT_SELECT + " WHERE attempt_id = ?", (row[0],)
            ).fetchone()
            if existing is None:
                destination.execute("INSERT INTO attempts VALUES " + _ATTEMPT_PLACEHOLDERS, row)
                continue
            assert existing == row or (
                existing[:-1] == row[:-1]
                and unpack_attempt_record(existing[-1]) == unpack_attempt_record(row[-1])
            ), (source, row[0])


def _assert_consistent_passes(connection: sqlite3.Connection) -> None:
    passing_artifacts: dict[tuple[str, int, str, str], tuple[str | None, ...]] = {}
    for row in connection.execute(_ATTEMPT_SELECT + " WHERE status = 'pass'"):
        attempt = _attempt_from_row(row)
        previous = passing_artifacts.setdefault(attempt.key, attempt.artifact_hashes)
        assert previous == attempt.artifact_hashes, (
            f"Divergent passing results for {attempt.key}: {previous} != {attempt.artifact_hashes}"
        )


def consolidate_results(results_root: str | os.PathLike[str]) -> Path:
    """Merge writer bundles into a validated canonical database atomically."""
    root = Path(results_root).resolve()
    writer_paths = sorted((root / WRITER_DIRECTORY).glob("*.sqlite"))
    assert writer_paths, f"No writer bundles found under {root / WRITER_DIRECTORY}"
    experiment_id = root.name
    destination = root / CANONICAL_FILENAME
    sources = ([destination] if destination.is_file() else []) + writer_paths
    descriptor, temporary_name = tempfile.mkstemp(
        dir=root, prefix=f".{CANONICAL_FILENAME}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with closing(sqlite3.connect(temporary, timeout=60)) as connection:
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA foreign_keys=ON")
            _initialise(connection, experiment_id=experiment_id, bundle_writer="canonical")
            connection.commit()
            connection.execute("BEGIN IMMEDIATE")
            for source in sources:
                _copy_database_rows(source, connection)
            connection.commit()
            assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            _assert_consistent_passes(connection)
            _validate_frozen_splits(connection, load_manifest(root))
        temporary.chmod(0o640)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def merge_results(sources: list[str | os.PathLike[str]], output: str | os.PathLike[str]) -> Path:
    """Combine separate model runs into a new, validated SQLite result bundle.

    Each source is a database or a result root containing a canonical database
    and/or writer bundles. Inputs are read-only; the output must not exist.
    """
    destination = Path(output).resolve()
    assert not destination.exists(), f"Output already exists: {destination}"
    paths = []
    for source in sources:
        path = Path(source).resolve()
        if path.is_dir():
            bundles = [path / CANONICAL_FILENAME] if (path / CANONICAL_FILENAME).is_file() else []
            bundles.extend(sorted((path / WRITER_DIRECTORY).glob("*.sqlite")))
            assert bundles, f"No result bundles under {path}"
            paths.extend(bundles)
        else:
            assert path.is_file(), f"Missing source database: {path}"
            paths.append(path)
    paths = list(dict.fromkeys(paths))
    assert paths, "At least one source database is required"
    assert destination not in paths, "Output must be separate from every input"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".merge-results-", dir=destination.parent) as work:
        temporary = Path(work) / CANONICAL_FILENAME
        provenance = []
        with _connect(temporary) as connection:
            _initialise(
                connection, experiment_id=destination.parent.name, bundle_writer="canonical"
            )
            connection.commit()
            for source in paths:
                snapshot = snapshot_database(source, Path(work) / "source.sqlite")
                with _connect(snapshot, read_only=True) as reader:
                    provenance.append(
                        {
                            "filename": source.name,
                            "snapshot_sha256": sha256_file(snapshot),
                            "metadata": dict(reader.execute("SELECT key, value FROM metadata")),
                            "cells": dict(reader.execute("SELECT cell, config_json FROM cells")),
                        }
                    )
                _copy_database_rows(snapshot, connection, merge_models=True)
                snapshot.unlink()
            _assert_consistent_passes(connection)
            with closing(connection.execute(_ATTEMPT_SELECT)) as cursor:
                consistent_truth_hashes(_attempt_from_row(row) for row in cursor)
            missing = connection.execute(
                "SELECT attempt_id FROM attempts WHERE status = 'pass' "
                "AND (prediction_hash IS NULL OR ground_truth_hash IS NULL) LIMIT 1"
            ).fetchone()
            assert missing is None, f"Passing attempt lacks prediction or ground truth: {missing}"
            connection.execute(
                "INSERT INTO metadata VALUES ('merge_sources', ?)", (_canonical_json(provenance),)
            )
            connection.commit()
            assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            assert not connection.execute("PRAGMA foreign_key_check").fetchall()
        temporary.chmod(0o640)
        # Linking publishes the complete file and refuses a concurrently created output.
        os.link(temporary, destination)
    return destination


def import_legacy_results(
    results_root: str | os.PathLike[str], *, bundle_writer: str = "legacy"
) -> Path:
    """Import the authoritative current JSON/CSV tree into one writer bundle.

    Source files are read only.  Stable content-derived attempt ids make the import
    idempotent, including after an interrupted import.
    """
    root = Path(results_root).resolve()
    assert root.is_dir(), root
    split_manifest = load_manifest(root)
    bundle_writer = _safe_writer_id(bundle_writer)
    destination = root / WRITER_DIRECTORY / f"{bundle_writer}.sqlite"
    cells = sorted(path.parent for path in root.glob("cap_*/config.json"))
    if not cells and (root / "config.json").is_file():
        cells = [root]
    assert cells, f"No configured result cells found under {root}"

    _ensure_writer(destination, experiment_id=root.name, bundle_writer=bundle_writer)
    with _connect(destination) as connection:
        connection.execute("BEGIN IMMEDIATE")
        _initialise(connection, experiment_id=root.name, bundle_writer=bundle_writer)
        connection.commit()
        for cell_dir in cells:
            cell = cell_dir.name if cell_dir != root else "run"
            config = json.loads((cell_dir / "config.json").read_text(encoding="utf-8"))
            connection.execute("BEGIN IMMEDIATE")
            _register_cell(connection, cell, config)
            for stats_path in sorted(cell_dir.glob("seed_*/stats/*.json")):
                seed_dir = stats_path.parent.parent
                seed = int(seed_dir.name.removeprefix("seed_"))
                record = json.loads(stats_path.read_text(encoding="utf-8"))
                assert record["status"] in TERMINAL_STATES, stats_path
                dataset = record["dataset"]
                model = record["model"]
                predictions = seed_dir / "predictions"
                paths = {
                    "prediction": predictions / f"{dataset}_{model}_predictions.csv",
                    "probability": predictions / f"{dataset}_{model}_proba.csv",
                    "ground_truth": predictions / f"{dataset}_ground_truth.csv",
                }
                if record["status"] == "pass":
                    assert paths["prediction"].is_file(), paths["prediction"]
                    assert paths["ground_truth"].is_file(), paths["ground_truth"]
                    if "datasets_classification" in config:
                        classification = set(config["datasets_classification"])
                        dataset_name = dataset.rsplit("_", 1)[0]
                        if dataset_name in classification:
                            assert paths["probability"].is_file(), paths["probability"]
                artifact_payloads = {
                    kind: path.read_bytes() if path.is_file() else None
                    for kind, path in paths.items()
                }
                if record["status"] == "pass":
                    prediction_frame = _bytes_frame(artifact_payloads["prediction"])
                    ground_truth_frame = _bytes_frame(artifact_payloads["ground_truth"])
                    assert prediction_frame.index.equals(ground_truth_frame.index), stats_path
                    if artifact_payloads["probability"] is not None:
                        probability_frame = _bytes_frame(artifact_payloads["probability"])
                        assert probability_frame.index.equals(ground_truth_frame.index), stats_path
                hashes = {
                    kind: _insert_blob(connection, kind, payload)
                    for kind, payload in artifact_payloads.items()
                }
                legacy_hashes = {
                    kind: _sha256(data) if data is not None else None
                    for kind, data in artifact_payloads.items()
                }
                if split_manifest is not None and hashes["ground_truth"] is not None:
                    validate_truth(split_manifest, seed, dataset, legacy_hashes["ground_truth"])
                timestamp = (
                    record["timestamp"]
                    if "timestamp" in record
                    else datetime.fromtimestamp(stats_path.stat().st_mtime, UTC)
                    .isoformat()
                    .replace("+00:00", "Z")
                )
                payload = dict(record)
                payload["timestamp"] = timestamp
                payload["writer_id"] = bundle_writer
                payload["host"] = "legacy-import"
                legacy_record_json = _canonical_json(payload)
                log_file = seed_dir / "logs" / f"{dataset}_{model}.log"
                # Keep attempt IDs stable for trees imported by earlier versions.
                log_digest = sha256_file(log_file) if log_file.is_file() else None
                identity = _canonical_json(
                    {
                        "source": stats_path.relative_to(root).as_posix(),
                        "record": payload,
                        "artifacts": {**legacy_hashes, "log": log_digest},
                    }
                ).encode("utf-8")
                attempt_id = _sha256(identity)
                if (
                    "reason" in payload
                    and payload["reason"] == "fit_error"
                    and log_has_memory_failure(log_file)
                ):
                    payload["log_memory_failure"] = True
                record_json = _canonical_json(payload)
                summary, compressed_record = pack_attempt_record(record_json)
                row = (
                    attempt_id,
                    cell,
                    seed,
                    dataset,
                    model,
                    payload["status"],
                    payload["reason"] if "reason" in payload else "",
                    timestamp,
                    summary,
                    hashes["prediction"],
                    hashes["probability"],
                    hashes["ground_truth"],
                    compressed_record,
                )
                existing = connection.execute(
                    _ATTEMPT_SELECT + " WHERE attempt_id = ?", (attempt_id,)
                ).fetchone()
                if existing is not None:
                    assert (
                        existing[:8] == row[:8]
                        and unpack_attempt_record(existing[-1]) in (legacy_record_json, record_json)
                        and existing[9:12] == row[9:12]
                    ), stats_path
                    continue
                connection.execute(
                    "INSERT INTO attempts VALUES " + _ATTEMPT_PLACEHOLDERS,
                    row,
                )
            connection.commit()
    return destination
