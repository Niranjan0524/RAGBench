"""Check local source snapshots against the manifest without network access."""

import hashlib
import json
from pathlib import Path


def load_documents(manifest: Path, *, expanded: bool = False) -> list[dict]:
    config = json.loads(manifest.read_text(encoding="utf-8"))
    documents = config["documents"]
    if not expanded and "pilot_ids" in config:
        ids = config["pilot_ids"]
        documents = [doc for doc in documents if doc["id"] in ids]
        if [doc["id"] for doc in documents] != ids:
            raise ValueError("Missing or reordered pilot sources")
    if not documents:
        raise ValueError("The source manifest is empty")
    return documents


def verify_sources(manifest: Path) -> bool:
    return verify_documents(load_documents(manifest), manifest.parent / "raw")


def verify_documents(documents: list[dict], raw: Path) -> bool:
    success = True
    for document in documents:
        filename = document["filename"]
        if not filename or Path(filename).name != filename:
            raise ValueError(f"Expected a filename under data/raw, got {filename!r}")
        path = raw / filename
        try:
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
        except OSError as error:
            print(f"ERROR {path}: {error.strerror}")
            success = False
            continue

        if digest != document["sha256"]:
            print(f"CHANGED {path}: SHA-256 mismatch")
            success = False
        else:
            print(f"OK {path}")
    return success


if __name__ == "__main__":
    raise SystemExit(0 if verify_sources(Path("data/manifest.json")) else 1)
