import hashlib
import json

import pandas as pd
import pytest

from tabbench_bio import dashboard, doctor, io_utils, metric_cache
from tabbench_bio.bio.loaders import mgnify


@pytest.mark.parametrize("kind", ["json", "pickle", "csv", "parquet"])
@pytest.mark.parametrize("failure", [None, "fsync", "replace"])
def test_atomic_writers_preserve_data_and_remove_temporary_files(
    tmp_path, monkeypatch, kind, failure
):
    if kind == "parquet":
        pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"target": [1, 2]})
    writers = {
        "json": lambda path: io_utils.atomic_write_json(path, frame.to_dict("list")),
        "pickle": lambda path: io_utils.atomic_to_pickle(frame, path),
        "csv": lambda path: io_utils.atomic_to_csv(frame, path, index=False),
        "parquet": lambda path: io_utils.atomic_to_parquet(frame, path, index=False),
    }
    path = tmp_path / f"artifact.{kind}"
    path.write_bytes(b"previous artifact")

    def interrupted(*args):
        raise OSError("interrupted publication")

    if failure:
        monkeypatch.setattr(io_utils.os, failure, interrupted)
        with pytest.raises(OSError, match="interrupted publication"):
            writers[kind](path)
        assert path.read_bytes() == b"previous artifact"
    else:
        writers[kind](path)
        if kind == "json":
            assert json.loads(path.read_text(encoding="utf-8")) == frame.to_dict("list")
        else:
            reader = {"pickle": pd.read_pickle, "csv": pd.read_csv, "parquet": pd.read_parquet}[
                kind
            ]
            pd.testing.assert_frame_equal(reader(path), frame)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "payload", [b"", b"abc", b"0123456789" * 100000], ids=["empty", "small", "large"]
)
def test_file_checksum(tmp_path, payload):
    path = tmp_path / "artifact"
    path.write_bytes(payload)
    assert io_utils.sha256_file(path) == hashlib.sha256(payload).hexdigest()


def test_read_lf_bytes_normalizes_crlf_without_altering_lf(tmp_path):
    lf_bytes = b'{"a": 1,\n "b": "line1\\nline2"}\n'
    crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
    lf_path = tmp_path / "lf.json"
    crlf_path = tmp_path / "crlf.json"
    lf_path.write_bytes(lf_bytes)
    crlf_path.write_bytes(crlf_bytes)

    assert io_utils.read_lf_bytes(lf_path) == lf_bytes
    assert io_utils.read_lf_bytes(crlf_path) == lf_bytes
    assert (
        hashlib.sha256(io_utils.read_lf_bytes(crlf_path)).hexdigest()
        == hashlib.sha256(lf_bytes).hexdigest()
    )


def test_text_file_digests_are_invariant_to_crlf(tmp_path, monkeypatch):
    lf_json = b'{"MGYS00000001": {"SRS1": "p1"}}\n'
    lf_map = tmp_path / "mgnify_lf.json"
    crlf_map = tmp_path / "mgnify_crlf.json"
    lf_map.write_bytes(lf_json)
    crlf_map.write_bytes(lf_json.replace(b"\n", b"\r\n"))
    monkeypatch.setattr(mgnify, "GROUP_MAP_PATH", lf_map)
    expected_mgnify = mgnify.grouping_digest()
    monkeypatch.setattr(mgnify, "GROUP_MAP_PATH", crlf_map)
    assert mgnify.grouping_digest() == expected_mgnify

    lf_dir = tmp_path / "elo_lf"
    crlf_dir = tmp_path / "elo_crlf"
    lf_dir.mkdir()
    crlf_dir.mkdir()
    src = b"def f():\n    return 1\n"
    (lf_dir / "elo.py").write_bytes(src)
    (crlf_dir / "elo.py").write_bytes(src.replace(b"\n", b"\r\n"))
    monkeypatch.setattr(dashboard, "DOMAIN_ELO_IMPLEMENTATION_FILES", (lf_dir / "elo.py",))
    expected_elo = dashboard.domain_elo_algorithm_sha256()
    monkeypatch.setattr(dashboard, "DOMAIN_ELO_IMPLEMENTATION_FILES", (crlf_dir / "elo.py",))
    assert dashboard.domain_elo_algorithm_sha256() == expected_elo

    lf_metric_dir = tmp_path / "metric_lf"
    crlf_metric_dir = tmp_path / "metric_crlf"
    for base, payload_bytes in (
        (lf_metric_dir, src),
        (crlf_metric_dir, src.replace(b"\n", b"\r\n")),
    ):
        (base / "metrics").mkdir(parents=True)
        for rel in (
            "fold_metrics.py",
            "metric_cache.py",
            "dataset.py",
            "metrics/__init__.py",
            "metrics/utils.py",
            "metrics/classification.py",
            "metrics/regression.py",
        ):
            (base / rel).write_bytes(payload_bytes)
    monkeypatch.setattr(metric_cache, "__file__", str(lf_metric_dir / "metric_cache.py"))
    expected_metric = metric_cache.metric_algorithm_sha256()
    monkeypatch.setattr(metric_cache, "__file__", str(crlf_metric_dir / "metric_cache.py"))
    assert metric_cache.metric_algorithm_sha256() == expected_metric

    skill_root = tmp_path / "repo"
    canonical = skill_root / "skills" / doctor.SKILL_NAME
    canonical.mkdir(parents=True)
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    skill_text = b"---\nlicense: EUPL-1.2\n---\nBody\n"
    (canonical / "SKILL.md").write_bytes(skill_text.replace(b"\n", b"\r\n"))
    (site_dir / "skill.md").write_bytes(skill_text)
    assert doctor.check_skill(skill_root, site_dir=site_dir) == []
