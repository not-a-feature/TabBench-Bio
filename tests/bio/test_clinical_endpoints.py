import hashlib
import io
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tabbench_bio.bio.adapter import load_bio_dataset
from tabbench_bio.bio.datasets import get_spec
from tabbench_bio.bio.fingerprint import spec_fingerprint
from tabbench_bio.bio.loaders.tcga import TcgaLoader


@pytest.fixture
def serve_release(monkeypatch):
    def serve(spec, **manifest):
        payload = json.dumps(
            {"fetch_id": spec.fetch_id, "target": spec.target, "sources": [], **manifest}
        ).encode()
        spec = replace(spec, download_sha256=hashlib.sha256(payload).hexdigest())
        monkeypatch.setattr("tabbench_bio.bio.adapter.get_spec", lambda _: spec)
        monkeypatch.setattr("tabbench_bio.io_utils.urlopen", lambda *a, **kw: io.BytesIO(payload))
        return spec

    return serve


@pytest.mark.parametrize("legacy_cache", [False, True])
def test_tcga_clinical_release_preserves_identity_and_order(
    legacy_cache, tmp_path, monkeypatch, serve_release
):
    rows = [
        {
            "profile": profile,
            "patient": f"patient-{profile}",
            "label": label,
            "plate": "test-plate",
            "tissue_source_site": "test-site",
            "primary_site": "test-subsite",
        }
        for profile, label in [("b", "G1"), ("a", "G2"), ("c", "G3")]
    ]
    legacy = get_spec("TCGA-TCGA-HNSC_Gene-Expression-Quantification")
    spec = replace(
        get_spec("TCGA-HNSC-Grade"),
        bio_id="test-clinical-grade",
        download_url="https://example.org/synthetic-grade.json",
    )
    spec = serve_release(spec, legacy_bio_id=legacy.bio_id, rows=rows)
    profiles = [row["profile"] for row in rows]
    patients = {row["profile"]: row["patient"] for row in rows}
    matrix = pd.DataFrame({"gene": range(len(rows))}, index=profiles)
    if legacy_cache:
        TcgaLoader(cache_dir=tmp_path / "tcga_raw")._save_cache(
            legacy, matrix.iloc[::-1], dict.fromkeys(profiles, "Primary Tumor"), patients
        )

    def download(loader, session, *, file_ids, cfg):
        assert not legacy_cache
        assert file_ids == profiles
        return matrix.iloc[::-1]

    monkeypatch.setattr(TcgaLoader, "_download_matrix", download)
    raw = load_bio_dataset(spec.bio_id, cache_dir=str(tmp_path))
    pd.testing.assert_frame_equal(raw.X, matrix)
    assert raw.X.index.equals(raw.y.index) and raw.X.index.equals(raw.groups.index)
    assert raw.y.name == spec.target and raw.y.tolist() == ["G1", "G2", "G3"]
    assert raw.groups.to_dict() == patients
    assert raw.metadata["clinical_release_sha256"] == spec.download_sha256


def test_mgnify_t2d_uses_release_labels_and_normalizes_features(
    tmp_path, monkeypatch, serve_release
):
    rows = [
        {"profile": "second", "sample": "sample2", "label": "Control", "stage": "stage I"},
        {"profile": "first", "sample": "sample1", "label": "T2D", "stage": "stage II"},
    ]
    spec = serve_release(get_spec("MGYS00005285-T2D"), rows=rows)
    groups = tmp_path / "groups.json"
    groups.write_text(
        json.dumps(
            {
                spec.fetch_id: {
                    "sample_groups": {"sample1": "participant1", "sample2": "participant2"},
                    "rule": "sample grouping",
                    "sources": [],
                }
            }
        )
    )
    monkeypatch.setattr("tabbench_bio.bio.loaders.mgnify.GROUP_MAP_PATH", groups)
    counts = pd.DataFrame(
        {"first": [1, 3], "second": [3, 1], "excluded": [999, 999]}, index=["IPR001", "IPR002"]
    )
    cache = tmp_path / "mgnify_raw"
    cache.mkdir()
    counts.to_csv(cache / "MGYS00005285_IPR_abundances.tsv", sep="\t", index_label="IPR")

    raw = load_bio_dataset(spec.bio_id, cache_dir=str(tmp_path))
    assert raw.X.shape == (2, 2)
    np.testing.assert_allclose(np.expm1(raw.X).sum(axis=1), 1_000_000)
    assert raw.y.name == spec.target and raw.y.tolist() == ["Control", "T2D"]
    assert raw.metadata["profile_accessions"] == ["second", "first"]
    assert raw.groups.tolist() == ["participant2", "participant1"]


def test_clinical_release_checksum_is_validated(tmp_path, monkeypatch):
    spec = get_spec("TCGA-BRCA-Histology")
    monkeypatch.setattr("tabbench_bio.io_utils.urlopen", lambda *a, **kw: io.BytesIO(b"wrong"))
    assert spec_fingerprint(spec) != spec_fingerprint(replace(spec, download_sha256="0" * 64))
    with pytest.raises(AssertionError, match="mismatch"):
        load_bio_dataset(spec.bio_id, cache_dir=str(tmp_path))
    assert not list((tmp_path / "clinical_endpoints").glob("*.json"))
