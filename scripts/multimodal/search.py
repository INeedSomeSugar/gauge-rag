"""Query the local CLIP gallery with a caption or an image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.multimodal.assets import ASSET_ROOT, DATA_ROOT, RUN_ROOT
from app.multimodal.data import SPLITS, load_dataset
from app.multimodal.index import build_gallery, check_unit_vectors, stable_ranks
from app.multimodal.models import ClipEncoder, Runtime
from app.multimodal.retrieval import Hit, MetadataIndex, minmax, rrf

METHODS = ("clip", "bm25", "rrf", "minmax")


def add_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--asset-root", type=Path, default=ASSET_ROOT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=RUN_ROOT / "vectors")


def add_runtime(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--precision", choices=("float16", "float32"), default="float32")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1911)


def dense_hits(index, scores, order, depth: int) -> list[Hit]:
    return [Hit(index.ids[i], float(scores[i])) for i in order[:depth]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    add_runtime(parser)
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--text")
    query.add_argument("--image", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--method", choices=METHODS, default="clip")
    parser.add_argument("--bm25-weight", type=float)
    args = parser.parse_args()
    if args.top_k < 1 or (args.text is not None and not args.text.strip()):
        parser.error("Provide a positive Top-K and a nonempty query")
    if args.image is not None and args.method != "clip":
        parser.error("Lexical metadata retrieval is defined for text-to-image queries")
    if args.method == "minmax" and args.bm25_weight is None:
        parser.error("Provide the validation-selected --bm25-weight")
    dataset = load_dataset(args.data_root, args.split)
    if args.limit_images is not None:
        dataset = dataset.sample(args.limit_images, args.seed)
    depth = max(50, args.top_k)
    build = None
    if args.method == "bm25":
        ranked = MetadataIndex(dataset).search(args.text, depth)
    else:
        runtime = Runtime(args.device, args.precision, args.threads, args.seed)
        clip = ClipEncoder(args.asset_root, runtime)
        gallery = build_gallery(dataset, clip, args.batch_size, args.cache_dir)
        build = gallery.build
        if args.image is not None:
            index, vector = gallery.captions, clip.encode_image([args.image])
        else:
            index, vector = gallery.images, clip.encode_text([args.text])
        check_unit_vectors(vector, 1, clip.dim)
        scores = index.similarities(vector[0])
        ranked = dense_hits(index, scores, stable_ranks(scores), depth)
        if args.method in ("rrf", "minmax"):
            sparse = MetadataIndex(dataset).search(args.text, depth)
            ranked = (
                rrf(ranked, sparse, 60)
                if args.method == "rrf"
                else minmax(ranked, sparse, args.bm25_weight)
            )
    result = []
    if args.image is not None:
        captions = {item.id: item for item in dataset.captions}
        result = [
            {
                "caption_id": hit.id,
                "image_id": captions[hit.id].image_id,
                "text": captions[hit.id].text,
                "score": hit.score,
            }
            for hit in ranked[: args.top_k]
        ]
    else:
        images = {item.id: item for item in dataset.images}
        result = [
            {"image_id": hit.id, "path": str(images[hit.id].path), "score": hit.score}
            for hit in ranked[: args.top_k]
        ]
    print(
        json.dumps(
            {"split": args.split, "method": args.method, "gallery_build": build, "hits": result},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
