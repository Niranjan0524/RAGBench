import hashlib
import json
import re
from datetime import date
from pathlib import Path

import pytest

from ragbench.verify_sources import verify_sources


def test_manifest_records_unique_sources_and_scope():
    manifest = Path(__file__).parents[1] / "data" / "manifest.json"
    documents = json.loads(manifest.read_text(encoding="utf-8"))["documents"]
    assert {"q4_fy26_release", "feed_ranking"} <= {d["id"] for d in documents}
    for field in ("id", "filename"):
        assert len({d[field] for d in documents}) == len(documents)
    for doc in documents:
        assert doc["title"] and doc["url"].startswith("https://")
        date.fromisoformat(doc["retrieved_on"])
        assert re.fullmatch(r"[a-f0-9]{64}", doc["sha256"])
        assert doc["filename"].endswith("." + doc["format"])
        if doc["format"] == "pdf":
            assert doc["pages"] and min(doc["pages"]) >= 1
        else:
            assert doc["format"] == "html" and doc["selector"]


@pytest.mark.parametrize("content", [b"original", b"changed", None])
def test_snapshot_check(tmp_path, content):
    raw = tmp_path / "raw"
    raw.mkdir()
    if content is not None:
        (raw / "sample.html").write_bytes(content)
    manifest = tmp_path / "manifest.json"
    doc = {"filename": "sample.html", "sha256": hashlib.sha256(b"original").hexdigest()}
    manifest.write_text(json.dumps({"documents": [doc]}), encoding="utf-8")

    assert verify_sources(manifest) == (content == b"original")
