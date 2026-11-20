"""One image with independently addressable caption annotations."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from app.local_embeddings import sha256_file

_IMAGE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.(jpg|jpeg|png|webp)", re.IGNORECASE)
_SHA256 = re.compile(r"[0-9a-f]{64}")
SPLITS = ("validation", "test")


def fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Caption:
    id: str
    image_id: str
    ordinal: int
    text: str


@dataclass(frozen=True)
class ImageItem:
    id: str
    path: Path
    sha256: str
    captions: tuple[Caption, ...]


@dataclass(frozen=True)
class Dataset:
    split: str
    images: tuple[ImageItem, ...]
    source: dict

    @property
    def captions(self) -> tuple[Caption, ...]:
        return tuple(caption for image in self.images for caption in image.captions)

    @property
    def fingerprint(self) -> str:
        return fingerprint(
            (
                self.split,
                self.source,
                [(i.id, i.sha256, [c.text for c in i.captions]) for i in self.images],
            )
        )

    def sample(self, count: int, seed: int) -> Dataset:
        if not 1 <= count <= len(self.images):
            raise ValueError("Invalid image sample size")
        positions = sorted(random.Random(seed).sample(range(len(self.images)), count))
        return Dataset(self.split, tuple(self.images[i] for i in positions), self.source)


def load_dataset(root: Path, split: str) -> Dataset:
    if split not in SPLITS:
        raise ValueError(f"Unsupported split: {split}")
    directory = root / split
    raw = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if raw["split"] != split or raw["schema"] != 1:
        raise ValueError("Dataset manifest schema or split mismatch")
    images_dir = (directory / "images").resolve()
    by_id: dict[str, ImageItem] = {}
    by_digest: dict[str, str] = {}
    for row in raw["images"]:
        image_id, digest, captions = row["id"], row["sha256"], row["captions"]
        if not _IMAGE_ID.fullmatch(image_id) or not _SHA256.fullmatch(digest):
            raise ValueError(f"Invalid image identity: {image_id}")
        if (
            not isinstance(captions, list)
            or not captions
            or not all(isinstance(text, str) and text.strip() for text in captions)
        ):
            raise ValueError(f"Invalid caption list: {image_id}")
        path = (images_dir / image_id).resolve()
        if path.parent != images_dir or sha256_file(path) != digest:
            raise ValueError(f"Invalid image path or checksum: {image_id}")
        item = ImageItem(
            image_id,
            path,
            digest,
            tuple(Caption(f"{image_id}#{i}", image_id, i, text) for i, text in enumerate(captions)),
        )
        if image_id in by_id and item != by_id[image_id]:
            raise ValueError(f"Conflicting rows for image: {image_id}")
        if digest in by_digest and by_digest[digest] != image_id:
            raise ValueError(f"Duplicate image content: {image_id} and {by_digest[digest]}")
        by_id[image_id] = item
        by_digest[digest] = image_id
    if not by_id:
        raise ValueError("Empty image collection")
    return Dataset(split, tuple(by_id[key] for key in sorted(by_id)), raw["source"])


def assert_disjoint(left: Dataset, right: Dataset) -> None:
    ids = {image.id for image in left.images}.intersection(image.id for image in right.images)
    digests = {image.sha256 for image in left.images}.intersection(
        image.sha256 for image in right.images
    )
    if ids or digests:
        raise ValueError(f"Split leakage: {len(ids)} shared IDs, {len(digests)} shared hashes")
