import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from app.multimodal.data import assert_disjoint, load_dataset
from app.multimodal.index import ExactIndex, build_gallery, stable_ranks


@pytest.fixture
def dataset_files(tmp_path):
    def write(split, entries):
        directory = tmp_path / split
        images = directory / "images"
        images.mkdir(parents=True, exist_ok=True)
        rows = []
        for name, content, captions in entries:
            (images / name).write_bytes(content)
            rows.append(
                {"id": name, "sha256": hashlib.sha256(content).hexdigest(), "captions": captions}
            )
        (directory / "manifest.json").write_text(
            json.dumps(
                {"schema": 1, "split": split, "source": {"test_fixture": 1}, "images": rows}
            ),
            encoding="utf-8",
        )
        return tmp_path

    return write


def test_caption_ids_and_duplicate_rows(dataset_files):
    repeated = ("a.jpg", b"first", ["same text", "same text"])
    root = dataset_files("validation", [("b.jpg", b"second", ["other text"]), repeated, repeated])
    data = load_dataset(root, "validation")
    assert [item.id for item in data.images] == ["a.jpg", "b.jpg"]
    assert [cap.id for cap in data.captions] == ["a.jpg#0", "a.jpg#1", "b.jpg#0"]
    assert [cap.image_id for cap in data.captions] == ["a.jpg", "a.jpg", "b.jpg"]
    assert data.sample(1, 1911).fingerprint == data.sample(1, 1911).fingerprint
    assert data.sample(1, 1911).fingerprint != data.fingerprint


def test_verify_checksum_and_split_overlap(dataset_files):
    root = dataset_files("validation", [("a.jpg", b"first", ["caption"])])
    data = load_dataset(root, "validation")
    dataset_files("test", [("another.jpg", b"first", ["different"])])
    with pytest.raises(ValueError, match="1 shared hashes"):
        assert_disjoint(data, load_dataset(root, "test"))
    dataset_files("test", [("a.jpg", b"second", ["different"])])
    with pytest.raises(ValueError, match="1 shared IDs"):
        assert_disjoint(data, load_dataset(root, "test"))
    data.images[0].path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_dataset(root, "validation")


def test_exact_duplicate_images_and_conflicting_annotations_rejected(dataset_files):
    root = dataset_files("validation", [("a.jpg", b"first", ["a"]), ("b.jpg", b"first", ["b"])])
    with pytest.raises(ValueError, match="Duplicate image content"):
        load_dataset(root, "validation")
    dataset_files("validation", [("a.jpg", b"first", ["a"]), ("a.jpg", b"first", ["b"])])
    with pytest.raises(ValueError, match="Conflicting rows"):
        load_dataset(root, "validation")


class FixtureEncoder:
    dim = 2

    def __init__(self, revision):
        self.info = {"revision": revision, "dimension": self.dim}
        self.calls = []

    def encode_image(self, paths: list[Path]):
        self.calls.append(("image", len(paths)))
        return np.array([[1, 0] if path.name == "a.jpg" else [0, 1] for path in paths], np.float32)

    def encode_text(self, texts: list[str]):
        self.calls.append(("text", len(texts)))
        return np.array([[1, 0] if text == "a" else [0, 1] for text in texts], np.float32)


def test_cache_is_content_and_model_bound(dataset_files, tmp_path):
    root = dataset_files(
        "validation", [("a.jpg", b"first", ["a", "a"]), ("b.jpg", b"second", ["b"])]
    )
    data = load_dataset(root, "validation")
    directory = tmp_path / "cache"
    encoder = FixtureEncoder("first")
    cold = build_gallery(data, encoder, 1, directory)
    warm = build_gallery(data, encoder, 1, directory)
    assert encoder.calls == [("image", 1), ("image", 1), ("text", 1), ("text", 1)]
    assert cold.build["text"]["unique"] == 2
    assert warm.build["text"]["cache_hit"]
    assert cold.captions.ids == ("a.jpg#0", "a.jpg#1", "b.jpg#0")
    assert cold.captions.vectors.tolist() == warm.captions.vectors.tolist()
    changed = build_gallery(data, FixtureEncoder("second"), 1, directory)
    assert not changed.build["text"]["cache_hit"]


def test_exact_cosine_stable_ties_and_nonfinite_input():
    index = ExactIndex(("a", "b", "c"), np.array([[1, 0], [1, 0], [0, 1]], np.float32))
    scores = index.similarities(np.array([1, 0], np.float32))
    assert scores.tolist() == [1, 1, 0]
    assert stable_ranks(scores).tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="normalized"):
        ExactIndex(("a",), np.array([[float("nan"), 0]], np.float32))
