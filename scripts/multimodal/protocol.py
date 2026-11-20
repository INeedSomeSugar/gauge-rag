"""Validation-to-test bindings for the Flickr8k experiment."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from app.local_embeddings import sha256_file
from app.multimodal.assets import ASSET_LOCK
from app.multimodal.data import Dataset, assert_disjoint, load_dataset
from app.multimodal.models import Runtime

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "evaluation/multimodal/protocol.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def source_binding(protocol: Path) -> dict:
    paths = [
        *sorted((ROOT / "app/multimodal").glob("*.py")),
        ASSET_LOCK,
        *(ROOT / f"app/{name}.py" for name in ("rank_fusion", "retrieval", "tokenization")),
        *(
            ROOT / f"scripts/multimodal/{name}.py"
            for name in ("prepare", "protocol", "evaluate", "search")
        ),
    ]
    return {
        "protocol_sha256": sha256_file(protocol),
        "files": {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in paths},
    }


def validate_config(config: dict) -> None:
    if config["recall_k"] != [1, 5, 10] or config["rerank_k"] != 10:
        raise ValueError("This experiment requires R@1/5/10 and a ten-candidate ITM prefix")
    if config["fusion_depth"] < 10 or config["rrf_k"] <= 0:
        raise ValueError("Invalid fusion depth or RRF constant")
    if any(not 0 < weight < 1 for weight in config["minmax_bm25_weights"]):
        raise ValueError("Invalid min-max weights")
    if any(not 0 < fraction <= 0.5 for fraction in config["gate_budget_grid"]):
        raise ValueError("Validation rerank budgets must be in (0, 0.5]")
    if any(value <= 0 for value in config["batches"].values()):
        raise ValueError("Batch sizes must be positive")


def open_run(protocol: Path, data_root: Path, split: str, selection: Path | None):
    config = read_json(protocol)
    validate_config(config)
    binding = source_binding(protocol)
    selected = None
    if split == "test":
        if selection is None:
            raise ValueError("A frozen validation selection is required")
        selected = read_json(selection)
        if selected["selection_split"] != "validation" or selected["binding"] != binding:
            raise ValueError("The protocol or implementation changed after validation")
        validation = load_dataset(data_root, "validation")
        if selected["validation_fingerprint"] != validation.fingerprint:
            raise ValueError("Validation data changed after selection")
    elif selection is not None:
        raise ValueError("Selection only applies to held-out execution")
    dataset = load_dataset(data_root, split)
    assert_standard_size(dataset, config)
    if split == "test":
        assert_disjoint(validation, dataset)
    return config, binding, selected, dataset


def assert_standard_size(dataset: Dataset, config: dict) -> None:
    if len(dataset.images) != config["expected_split_images"] or any(
        len(image.captions) != config["expected_captions_per_image"] for image in dataset.images
    ):
        raise ValueError("Formal evaluation requires the full declared split")


def experiment_runtime(config: dict) -> Runtime:
    return Runtime(**config["runtime"], seed=config["seed"])
