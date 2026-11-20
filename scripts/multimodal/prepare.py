"""Verify the Flickr8k mirror against the original split IDs and captions."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from app.multimodal.assets import ASSET_ROOT, DATA_ROOT, asset_lock, verify_file
from app.multimodal.data import SPLITS, assert_disjoint, load_dataset


def original_annotations(archive: Path, split: str) -> dict[str, tuple[str, ...]]:
    split_name = {"validation": "dev", "test": "test"}[split]
    with ZipFile(archive) as source:
        ids = source.read(f"Flickr_8k.{split_name}Images.txt").decode("ascii").split()
        if len(set(ids)) != 1000 or len(ids) != 1000:
            raise ValueError(f"Unexpected standard Flickr8k {split} IDs")
        if any(not re.fullmatch(r"[0-9]+_[a-f0-9]+\.jpg", image_id) for image_id in ids):
            raise ValueError(f"Unexpected image filename in original {split} list")
        captions: dict[str, dict[int, str]] = {image_id: {} for image_id in ids}
        with source.open("Flickr8k.token.txt") as annotations:
            for row in annotations:
                identifier, _, text = row.partition(b"\t")
                name, _, index = identifier.partition(b"#")
                image_id = name.decode("ascii")
                if image_id in captions:
                    captions[image_id][int(index)] = text.decode("utf-8").strip()
    return {
        image_id: tuple(group[ordinal] for ordinal in range(5))
        for image_id, group in captions.items()
    }


def prepare(asset_root: Path, data_root: Path, split: str) -> None:
    import pyarrow.parquet as pq

    lock = asset_lock()["flickr8k"]
    source_directory = asset_root / lock["directory"]
    (name,) = [name for name in lock["files"] if name.startswith(f"{split}-")]
    annotation = "Flickr8k_text.zip"
    for filename in (annotation, name):
        verify_file(source_directory / filename, lock["files"][filename])
    provenance = {
        "dataset": "Flickr8k",
        "repository": lock["repository"],
        "revision": lock["revision"],
        "parquet_sha256": lock["files"][name]["sha256"],
        "original_annotations_sha256": lock["files"][annotation]["sha256"],
    }
    target = data_root / split
    if target.exists():
        previous = load_dataset(data_root, split)
        if previous.source != provenance:
            raise ValueError(f"Source mismatch for existing split: {target}")
        if (data_root / "validation" / "manifest.json").exists() and split == "test":
            assert_disjoint(load_dataset(data_root, "validation"), previous)
        print(f"verified existing {split}: {len(previous.images)} images", flush=True)
        return

    labels = original_annotations(source_directory / annotation, split)
    signatures: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for image_id, captions in labels.items():
        signatures[tuple(" ".join(text.split()) for text in captions)].append(image_id)
    columns = ["image", *(f"caption_{i}" for i in range(5))]
    parquet = pq.ParquetFile(source_directory / name)
    data_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data_root) as temporary:
        staged_root = Path(temporary)
        image_root = staged_root / split / "images"
        image_root.mkdir(parents=True)
        rows: dict[str, dict] = {}
        duplicate_rows = 0
        recovered_names = 0
        for batch in parquet.iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                source_path = row["image"]["path"]
                signature = tuple(" ".join(row[column].split()) for column in columns[1:])
                candidates = signatures[signature]
                name_in_row = Path(source_path).name if source_path else None
                if name_in_row in candidates:
                    image_id = name_in_row
                elif not name_in_row and len(candidates) == 1:
                    image_id = candidates[0]
                    recovered_names += 1
                else:
                    raise ValueError(f"Parquet captions do not verify for {split}: {source_path}")
                content = row["image"]["bytes"]
                digest = hashlib.sha256(content).hexdigest()
                if image_id in rows:
                    if rows[image_id]["sha256"] != digest:
                        raise ValueError(f"Conflicting image bytes: {image_id}")
                    duplicate_rows += 1
                    continue
                rows[image_id] = {"id": image_id, "sha256": digest, "captions": labels[image_id]}
                (image_root / image_id).write_bytes(content)
        if rows.keys() != labels.keys():
            raise ValueError(f"Missing official Flickr8k images in {split}")
        manifest = {
            "schema": 1,
            "split": split,
            "source": provenance,
            "audit": {
                "mirror_rows": parquet.metadata.num_rows,
                "duplicate_rows_collapsed": duplicate_rows,
                "names_recovered_from_caption_signatures": recovered_names,
            },
            "images": [rows[key] for key in sorted(rows)],
        }
        (staged_root / split / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        prepared = load_dataset(staged_root, split)
        if (data_root / "validation" / "manifest.json").exists() and split == "test":
            assert_disjoint(load_dataset(data_root, "validation"), prepared)
        (staged_root / split).rename(target)
    print(f"{split}: {len(prepared.images)} images, {len(prepared.captions)} captions", flush=True)
    print(json.dumps(manifest["audit"]), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--asset-root", type=Path, default=ASSET_ROOT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    prepare(args.asset_root, args.data_root, args.split)


if __name__ == "__main__":
    main()
