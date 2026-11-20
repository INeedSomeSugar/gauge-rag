"""Pinned assets shared by the offline runtime and explicit acquisition CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.local_embeddings import sha256_file

ASSET_ROOT = Path("work/multimodal/assets")
DATA_ROOT = Path("work/multimodal/flickr8k")
RUN_ROOT = Path("work/multimodal")
ASSET_LOCK = Path(__file__).resolve().parents[2] / "evaluation/multimodal/assets.json"


def asset_lock() -> dict:
    return json.loads(ASSET_LOCK.read_text(encoding="utf-8"))


def verify_file(path: Path, identity: dict) -> None:
    if not path.is_file() or path.stat().st_size != identity["bytes"]:
        raise ValueError(f"Missing file or wrong length: {path}")
    if "sha256" in identity:
        if sha256_file(path) != identity["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
    else:
        data = path.read_bytes()
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if digest != identity["git_blob"]:
            raise ValueError(f"Git blob mismatch: {path}")


def verify_model(root: Path, model: str) -> tuple[Path, dict]:
    identity = asset_lock()[model]
    directory = root / identity["directory"]
    for name, file_identity in identity["files"].items():
        verify_file(directory / name, file_identity)
    return directory, identity
