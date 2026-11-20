"""Frozen full-split Flickr8k quality evaluation and validation-only policy fitting."""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from app.local_embeddings import sha256_file
from app.multimodal.data import SPLITS, Dataset
from app.multimodal.index import Gallery, build_gallery, stable_ranks
from app.multimodal.metrics import ranking_metrics
from app.multimodal.models import BlipMatcher, ClipEncoder, batched
from app.multimodal.retrieval import MetadataIndex, margin, metadata_key, minmax, rerank_prefix, rrf
from scripts.multimodal.protocol import (
    DEFAULT_PROTOCOL,
    experiment_runtime,
    open_run,
    utc_now,
    write_json,
)
from scripts.multimodal.search import add_paths, dense_hits


@dataclass(frozen=True)
class Rankings:
    queries: tuple[str, ...]
    candidates: tuple[str, ...]
    gold: list[list[str]]
    scores: np.ndarray
    order: np.ndarray


def exact_rankings(dataset: Dataset, gallery: Gallery, depth: int) -> tuple[Rankings, Rankings]:
    by_caption = {caption.id: caption.image_id for caption in dataset.captions}
    by_image = {item.id: [caption.id for caption in item.captions] for item in dataset.images}
    images, captions = gallery.images.ids, gallery.captions.ids
    matrix = gallery.captions.vectors @ gallery.images.vectors.T
    t2i = Rankings(
        captions,
        images,
        [[by_caption[item]] for item in captions],
        matrix,
        stable_ranks(matrix)[:, :depth].copy(),
    )
    i2t = Rankings(
        images,
        captions,
        [by_image[item] for item in images],
        matrix.T,
        stable_ranks(matrix.T)[:, :depth].copy(),
    )
    return t2i, i2t


def score_itm(
    blip: BlipMatcher, dataset: Dataset, t2i: Rankings, i2t: Rankings, config: dict
) -> tuple[np.ndarray, np.ndarray, dict]:
    started = perf_counter()
    batch = config["batches"]
    gallery = blip.gallery([image.path for image in dataset.images], batch["blip_vision"])
    gallery_ms = (perf_counter() - started) * 1000
    depth = config["rerank_k"]
    caption_count = len(t2i.queries)
    indexed_texts = {caption.id: caption.text for caption in dataset.captions}
    texts = [indexed_texts[item] for item in t2i.queries]
    t_keys = t2i.order[:, :depth] * caption_count + np.arange(caption_count)[:, None]
    i_keys = np.arange(len(i2t.queries))[:, None] * caption_count + i2t.order[:, :depth]
    keys, inverse = np.unique(np.concatenate((t_keys.ravel(), i_keys.ravel())), return_inverse=True)
    scored = []
    started = perf_counter()
    print(f"BLIP matching pairs: {len(keys)} unique / {len(inverse)} requests", flush=True)
    for step, group in enumerate(batched(keys, batch["blip_pairs"]), 1):
        images = blip.torch.as_tensor(group // caption_count, device=blip.device)
        scored.append(blip.score([texts[i] for i in group % caption_count], gallery[images]))
        if step % 100 == 0:
            print(f"BLIP batches: {step}, elapsed {perf_counter() - started:.1f}s", flush=True)
    repeated = np.concatenate(scored)[inverse]
    return (
        repeated[: t_keys.size].reshape(t_keys.shape),
        repeated[t_keys.size :].reshape(i_keys.shape),
        {
            "gallery_ms": gallery_ms,
            "gallery_feature_shape": list(gallery.shape),
            "gallery_feature_bytes": gallery.numel() * gallery.element_size(),
            "pair_requests": len(inverse),
            "pair_forwards": len(keys),
            "pair_scoring_ms": (perf_counter() - started) * 1000,
            "gpu_peak_allocated_bytes": (
                blip.torch.cuda.max_memory_allocated() if blip.device == "cuda" else None
            ),
        },
    )


def choose_gate(rows: list[dict], fractions: list[float]) -> tuple[dict, list[dict]]:
    gaps = sorted(row["clip_margin"] for row in rows)
    trials = []
    for fraction in fractions:
        threshold = gaps[int(len(gaps) * fraction)]
        hits, triggers = 0, 0
        for row in rows:
            run_itm = row["clip_margin"] < threshold
            triggers += run_itm
            method = "fixed_blip" if run_itm else "clip"
            hits += row["rankings"][method][0] in row["gold"]
        trials.append(
            {
                "fraction": fraction,
                "threshold": threshold,
                "r1_hits": hits,
                "calls": triggers,
                "queries": len(rows),
            }
        )
    picked = min(trials, key=lambda row: (-row["r1_hits"], row["calls"], row["fraction"]))
    return picked, trials


def standard_rows(
    direction: str, ranking: Rankings, logits: np.ndarray | None, config: dict, policy: dict | None
) -> tuple[list[dict], dict | None, list[dict]]:
    depth = max(config["recall_k"])
    rows = []
    for i, query in enumerate(ranking.queries):
        prefix = ranking.order[i, :depth]
        gold = ranking.gold[i]
        ids = [ranking.candidates[pos] for pos in prefix]
        row = {
            "query_id": query,
            "image_id": gold[0] if direction == "t2i" else query,
            "gold": gold,
            "clip_margin": margin(ranking.scores[i], prefix),
            "clip_cosines": ranking.scores[i, prefix].tolist(),
            "rankings": {"clip": ids},
        }
        if logits is not None:
            row["itm_log_odds"] = logits[i].tolist()
            row["rankings"]["fixed_blip"] = [
                ranking.candidates[pos] for pos in rerank_prefix(prefix, logits[i])
            ]
        rows.append(row)
    trials = []
    if logits is not None:
        if policy is None:
            policy, trials = choose_gate(rows, config["gate_budget_grid"])
        gated = [row["clip_margin"] < policy["threshold"] for row in rows]
        random_gate = set(random.Random(config["seed"]).sample(range(len(rows)), sum(gated)))
        for i, row in enumerate(rows):
            methods = row["rankings"]
            methods["adaptive_blip"] = methods["fixed_blip"] if gated[i] else methods["clip"]
            methods["random_same_budget"] = (
                methods["fixed_blip"] if i in random_gate else methods["clip"]
            )
            row["calls"] = {
                "clip": False,
                "fixed_blip": True,
                "adaptive_blip": gated[i],
                "random_same_budget": i in random_gate,
            }
    return rows, policy, trials


def metadata_rows(
    dataset: Dataset, gallery: Gallery, t2i: Rankings, config: dict, selected_weight: float | None
) -> tuple[list[dict], dict]:
    started = perf_counter()
    lookup = {caption.id: caption for caption in dataset.captions}
    metadata = MetadataIndex(dataset)
    build_ms = (perf_counter() - started) * 1000
    depth = config["fusion_depth"]
    k = max(config["recall_k"])
    weights = [selected_weight] if selected_weight is not None else config["minmax_bm25_weights"]
    rows = []
    for i, query_id in enumerate(t2i.queries):
        query = lookup[query_id]
        if query.ordinal == 0 or metadata_key(query.text) in metadata.keys:
            continue
        dense = dense_hits(gallery.images, t2i.scores[i], t2i.order[i], depth)
        sparse = metadata.search(query.text, depth)
        rankings = {"clip": dense, "bm25": sparse, "rrf": rrf(dense, sparse, config["rrf_k"])}
        for weight in weights:
            rankings[f"minmax_{weight:g}"] = minmax(dense, sparse, weight)
        rows.append(
            {
                "query_id": query.id,
                "image_id": query.image_id,
                "gold": [query.image_id],
                "rankings": {name: [hit.id for hit in hits[:k]] for name, hits in rankings.items()},
            }
        )
    if selected_weight is None:
        trials = [
            {"weight": weight, **ranking_metrics(rows, f"minmax_{weight:g}", config["recall_k"])}
            for weight in weights
        ]
        selected_weight = min(trials, key=lambda item: (-item["hits"]["1"], item["weight"]))[
            "weight"
        ]
    else:
        trials = []
    for row in rows:
        row["rankings"]["minmax"] = row["rankings"][f"minmax_{selected_weight:g}"]
    return rows, {
        "selected_weight": selected_weight,
        "trials": trials,
        "excluded_exact_metadata_matches": len(t2i.queries) - len(dataset.images) - len(rows),
        "metadata_index_ms": build_ms,
        "metadata_total_ms": (perf_counter() - started) * 1000,
    }


def run(args) -> None:
    config, binding, selected, dataset = open_run(
        args.protocol, args.data_root, args.split, args.selection
    )
    if selected is not None and selected["with_blip"] == args.no_blip:
        raise ValueError("Test model arms must match validation")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    timestamp = utc_now()
    started = perf_counter()
    runtime = experiment_runtime(config)
    clip = ClipEncoder(args.asset_root, runtime)
    clip_load = (perf_counter() - started) * 1000
    if selected is not None and clip.info != selected["clip"]:
        raise ValueError("CLIP runtime or model differs from validation")
    gallery = build_gallery(dataset, clip, config["batches"]["clip"], args.cache_dir)
    dot_start = perf_counter()
    t2i, i2t = exact_rankings(dataset, gallery, config["fusion_depth"])
    storage = {"clip_load_ms": clip_load, "clip_gallery": gallery.build}
    storage["exact_similarities_and_order_ms"] = (perf_counter() - dot_start) * 1000
    print(f"{args.split}: CLIP galleries and exhaustive rankings complete", flush=True)
    blip_info = None
    t_logits = i_logits = None
    if not args.no_blip:
        model_start = perf_counter()
        blip = BlipMatcher(args.asset_root, runtime)
        storage["blip_load_ms"] = (perf_counter() - model_start) * 1000
        blip_info = blip.info
        if selected is not None and blip_info != selected["blip"]:
            raise ValueError("BLIP runtime or model differs from validation")
        t_logits, i_logits, storage["blip_quality"] = score_itm(blip, dataset, t2i, i2t, config)
    groups, policies, gate_trials = {}, {}, {}
    for name, ranking, logits in (("t2i", t2i, t_logits), ("i2t", i2t, i_logits)):
        policy = selected["gate"][name] if selected is not None and not args.no_blip else None
        groups[name], policies[name], gate_trials[name] = standard_rows(
            name, ranking, logits, config, policy
        )
    weight = selected["minmax_bm25_weight"] if selected is not None else None
    groups["metadata_t2i"], fusion = metadata_rows(dataset, gallery, t2i, config, weight)
    metrics = {}
    raw = args.output_dir / "rankings.jsonl.gz"
    with gzip.open(raw, "xt", encoding="utf-8", newline="\n") as stream:
        for group, rows in groups.items():
            methods = rows[0]["rankings"]
            metrics[group] = {}
            for method in methods:
                metric = ranking_metrics(rows, method, config["recall_k"])
                if "calls" in rows[0]:
                    calls = sum(row["calls"][method] for row in rows)
                    metric.update(
                        rerank_queries=calls,
                        rerank_call_rate=calls / len(rows),
                        rerank_pairs=calls * config["rerank_k"],
                    )
                metrics[group][method] = metric
            for row in rows:
                stream.write(json.dumps({"group": group, **row}, allow_nan=False) + "\n")
    selection_hash = sha256_file(args.selection) if args.selection else None
    summary = {
        "split": dataset.split,
        "source": dataset.source,
        "dataset_fingerprint": dataset.fingerprint,
        "images": len(dataset.images),
        "captions": len(dataset.captions),
        "config": config,
        "binding": binding,
        "argv": sys.argv,
        "started_utc": timestamp,
        "runtime_seconds": perf_counter() - started,
        "clip": clip.info,
        "blip": blip_info,
        "offline": storage,
        "fusion": fusion,
        "gate": policies,
        "gate_validation_trials": gate_trials,
        "metrics": metrics,
        "rankings_sha256": sha256_file(raw),
        "selection_sha256": selection_hash,
    }
    summary_path = args.output_dir / "quality.json"
    write_json(summary_path, summary)
    if dataset.split == "validation":
        write_json(
            args.output_dir / "selection.json",
            {
                "selection_split": "validation",
                "created_utc": utc_now(),
                "binding": binding,
                "validation_fingerprint": dataset.fingerprint,
                "validation_quality_sha256": sha256_file(summary_path),
                "with_blip": not args.no_blip,
                "clip": clip.info,
                "blip": blip_info,
                "minmax_bm25_weight": fusion["selected_weight"],
                "gate": policies,
            },
        )
    print(f"Saved {summary_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--no-blip", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
