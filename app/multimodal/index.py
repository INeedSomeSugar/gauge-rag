"""Content-bound embedding cache and exact cosine indexing."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Protocol

import numpy as np

from app.multimodal.data import Dataset, fingerprint


class Encoder(Protocol):
    dim: int
    info: dict

    def encode_text(self, texts: list[str]) -> np.ndarray: ...
    def encode_image(self, paths: list[Path]) -> np.ndarray: ...


def check_unit_vectors(matrix: np.ndarray, rows: int, dim: int) -> None:
    if matrix.shape != (rows, dim) or matrix.dtype != np.float32:
        raise ValueError(f"Unexpected embedding matrix: {matrix.shape} {matrix.dtype}")
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError("Expected finite L2-normalized embeddings")


def stable_ranks(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores, axis=-1, kind="stable")


@dataclass(frozen=True)
class ExactIndex:
    ids: tuple[str, ...]
    vectors: np.ndarray

    def __post_init__(self):
        if len(set(self.ids)) != len(self.ids) or self.vectors.ndim != 2:
            raise ValueError("Index IDs must be unique and aligned to a matrix")
        if self.ids != tuple(sorted(self.ids)):
            raise ValueError("Stable ordering requires sorted candidate IDs")
        check_unit_vectors(self.vectors, len(self.ids), self.vectors.shape[1])

    def similarities(self, query: np.ndarray) -> np.ndarray:
        return self.vectors @ query


@dataclass(frozen=True)
class Gallery:
    images: ExactIndex
    captions: ExactIndex
    build: dict


def _cached_vectors(
    directory: Path | None,
    namespace: tuple,
    values: list,
    content: list[str],
    encode: Callable,
    dim: int,
    batch_size: int,
) -> tuple[np.ndarray, dict]:
    started = perf_counter()
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    key = fingerprint((1, namespace, batch_size, content))
    file = directory / f"{key}.npy" if directory is not None else None
    hit = file is not None and file.is_file()
    unique: dict[str, int] = {}
    items = []
    reverse = []
    for value, identifier in zip(values, content, strict=True):
        if identifier not in unique:
            unique[identifier] = len(items)
            items.append(value)
        reverse.append(unique[identifier])
    if hit:
        vectors = np.load(file, allow_pickle=False)
    else:
        vectors = np.concatenate(
            [encode(items[i : i + batch_size]) for i in range(0, len(items), batch_size)]
        )
    check_unit_vectors(vectors, len(items), dim)
    if not hit and file is not None:
        file.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=file.parent, suffix=".part", delete=False) as save:
            temporary = Path(save.name)
            try:
                np.save(save, vectors, allow_pickle=False)
                save.close()
                os.replace(temporary, file)
            finally:
                temporary.unlink(missing_ok=True)
    return vectors[reverse], {
        "key": key,
        "requested": len(values),
        "unique": len(items),
        "encoded": 0 if hit else len(items),
        "cache_hit": bool(hit),
        "elapsed_ms": (perf_counter() - started) * 1000,
    }


def build_gallery(
    dataset: Dataset, encoder: Encoder, batch_size: int, cache_dir: Path | None
) -> Gallery:
    images, captions = dataset.images, tuple(sorted(dataset.captions, key=lambda item: item.id))
    image_vectors, image_info = _cached_vectors(
        cache_dir,
        ("image", encoder.info),
        [item.path for item in images],
        [item.sha256 for item in images],
        encoder.encode_image,
        encoder.dim,
        batch_size,
    )
    texts = [item.text for item in captions]
    text_vectors, text_info = _cached_vectors(
        cache_dir,
        ("text", encoder.info),
        texts,
        texts,
        encoder.encode_text,
        encoder.dim,
        batch_size,
    )
    return Gallery(
        ExactIndex(tuple(item.id for item in images), image_vectors),
        ExactIndex(tuple(item.id for item in captions), text_vectors),
        {"image": image_info, "text": text_info},
    )
