"""Frozen profile identities and clinical labels for replacement endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from tabbench_bio.io_utils import download_file

if TYPE_CHECKING:
    from tabbench_bio.bio.datasets import BioDatasetSpec


def clinical_endpoint(spec: BioDatasetSpec, cache_root: Path) -> dict | None:
    if spec.download_url is None:
        return None
    filename = Path(urlsplit(spec.download_url).path).name
    assert filename.endswith(".json") and spec.download_sha256, (
        f"{spec.bio_id}: clinical release requires a JSON file and SHA-256"
    )
    path = cache_root / "clinical_endpoints" / filename
    download_file(spec.download_url, path, checksum=spec.download_sha256)
    record = json.loads(path.read_bytes())
    profiles = [row["profile"] for row in record["rows"]]
    assert profiles and len(profiles) == len(set(profiles)), f"{spec.bio_id}: invalid profile IDs"
    assert (record["fetch_id"], record["target"]) == (spec.fetch_id, spec.target), (
        f"{spec.bio_id}: clinical endpoint does not match the registry"
    )
    return record
