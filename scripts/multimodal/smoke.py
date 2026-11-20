"""Exercise real local checkpoints on a fixed Flickr8k validation sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from app.multimodal.data import load_dataset
from app.multimodal.index import build_gallery, stable_ranks
from app.multimodal.models import BlipMatcher, ClipEncoder, Runtime
from scripts.multimodal.search import add_paths, add_runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    add_runtime(parser)
    parser.add_argument("--with-blip", action="store_true")
    parser.add_argument("--images", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output exists: {args.output}")
    data = load_dataset(args.data_root, "validation").sample(args.images, args.seed)
    runtime = Runtime(args.device, args.precision, args.threads, args.seed)
    started = perf_counter()
    clip = ClipEncoder(args.asset_root, runtime)
    clip_load = (perf_counter() - started) * 1000
    gallery = build_gallery(data, clip, 8, None)
    scores = gallery.captions.vectors @ gallery.images.vectors.T
    captions = {cap.id: cap for cap in data.captions}
    t2i = stable_ranks(scores)[:, 0]
    i2t = stable_ranks(scores.T)[:, 0]
    report = {
        "protocol": "validation smoke",
        "dataset_fingerprint": data.fingerprint,
        "image_count": len(data.images),
        "clip": clip.info,
        "clip_load_ms": clip_load,
        "clip_build": gallery.build,
        "t2i_top1_hits": sum(
            gallery.images.ids[pos] == captions[cap].image_id
            for cap, pos in zip(gallery.captions.ids, t2i, strict=True)
        ),
        "i2t_top1_hits": sum(
            captions[gallery.captions.ids[pos]].image_id == image
            for image, pos in zip(gallery.images.ids, i2t, strict=True)
        ),
    }
    if args.with_blip:
        started = perf_counter()
        blip = BlipMatcher(args.asset_root, runtime)
        model_load = (perf_counter() - started) * 1000
        paths = [image.path for image in data.images[: min(8, len(data.images))]]
        texts = [image.captions[1].text for image in data.images[: len(paths)]]
        started = perf_counter()
        features = blip.image_features(paths)
        vision_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        paired = blip.score(texts, features)
        scoring_ms = (perf_counter() - started) * 1000
        mismatched = blip.score(texts[1:] + texts[:1], features)
        if not np.isfinite(paired).all() or not np.isfinite(mismatched).all():
            raise ValueError("Non-finite BLIP score")
        if args.device == "cpu":
            reference = blip.forward_scores(texts, paths)
            np.testing.assert_allclose(reference, paired, atol=1e-5, rtol=1e-5)
            parity = float(np.max(np.abs(reference - paired)))
        else:
            parity = None
        report["blip"] = {
            **blip.info,
            "model_load_ms": model_load,
            "feature_shape": list(features.shape),
            "vision_and_preprocess_ms": vision_ms,
            "cross_attention_batch_ms": scoring_ms,
            "matching_log_odds": paired.tolist(),
            "rotated_caption_log_odds": mismatched.tolist(),
            "reference_forward_max_abs_error_cpu": parity,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
