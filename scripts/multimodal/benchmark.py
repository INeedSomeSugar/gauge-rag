"""Measure warm, serial, batch-one queries without cached query encodings or ITM scores."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from statistics import fmean
from time import perf_counter

from app.budget_evaluation import quantile
from app.local_embeddings import sha256_file
from app.multimodal.index import build_gallery, check_unit_vectors, stable_ranks
from app.multimodal.models import BlipMatcher, ClipEncoder
from app.multimodal.retrieval import MetadataIndex, margin, metadata_key, minmax, rerank_prefix, rrf
from scripts.multimodal.protocol import (
    DEFAULT_PROTOCOL,
    experiment_runtime,
    open_run,
    utc_now,
    write_json,
)
from scripts.multimodal.search import add_paths, dense_hits


TIMINGS = ("total_ms", "clip_ms", "vector_ms", "bm25_ms", "fusion_ms", "gate_ms", "itm_ms")


class OnlineQueries:
    def __init__(self, args, config, dataset, selection):
        self.config = config
        self.selection = selection
        self.images = {item.id: item for item in dataset.images}
        self.captions = {item.id: item for item in dataset.captions}
        runtime = experiment_runtime(config)
        started = perf_counter()
        self.clip = ClipEncoder(args.asset_root, runtime)
        self.offline = {"clip_load_ms": (perf_counter() - started) * 1000}
        if self.clip.info != selection["clip"]:
            raise ValueError("Benchmark CLIP runtime or weights have changed")
        self.gallery = build_gallery(dataset, self.clip, config["batches"]["clip"], args.cache_dir)
        self.offline["clip_gallery"] = self.gallery.build
        start_index = perf_counter()
        self.metadata = MetadataIndex(dataset)
        self.offline["metadata_index_ms"] = (perf_counter() - start_index) * 1000
        self.blip = self.vision = None
        if selection["with_blip"]:
            start_load = perf_counter()
            self.blip = BlipMatcher(args.asset_root, runtime)
            self.offline["blip_load_ms"] = (perf_counter() - start_load) * 1000
            if self.blip.info != selection["blip"]:
                raise ValueError("Benchmark BLIP runtime or weights have changed")
            start_gallery = perf_counter()
            self.vision = self.blip.gallery(
                [self.images[item].path for item in self.gallery.images.ids],
                config["batches"]["blip_vision"],
            )
            self.offline["blip_gallery_ms"] = (perf_counter() - start_gallery) * 1000
            self.offline["blip_gallery_bytes"] = self.vision.numel() * self.vision.element_size()

    def query(self, group: str, query: str, method: str) -> dict:
        started = perf_counter()
        timings = dict.fromkeys(TIMINGS, 0.0)
        is_image = group == "i2t"
        depth = self.config["fusion_depth"]
        text = None if is_image else self.captions[query].text
        sparse = []
        if method in ("bm25", "rrf", "minmax"):
            step = perf_counter()
            sparse = self.metadata.search(text, depth)
            timings["bm25_ms"] = (perf_counter() - step) * 1000
        called = 0
        gap = None
        if method == "bm25":
            result = [hit.id for hit in sparse[:10]]
        else:
            step = perf_counter()
            if is_image:
                image = self.images[query].path
                index, vector = self.gallery.captions, self.clip.encode_image([image])
            else:
                index, vector = self.gallery.images, self.clip.encode_text([text])
            check_unit_vectors(vector, 1, self.clip.dim)
            timings["clip_ms"] = (perf_counter() - step) * 1000
            step = perf_counter()
            scores = index.similarities(vector[0])
            order = stable_ranks(scores)
            timings["vector_ms"] = (perf_counter() - step) * 1000
            if method in ("rrf", "minmax"):
                step = perf_counter()
                dense = dense_hits(index, scores, order, depth)
                fused = (
                    rrf(dense, sparse, self.config["rrf_k"])
                    if method == "rrf"
                    else minmax(dense, sparse, self.selection["minmax_bm25_weight"])
                )
                result = [hit.id for hit in fused[:10]]
                timings["fusion_ms"] = (perf_counter() - step) * 1000
            else:
                step = perf_counter()
                top = order[: self.config["rerank_k"]]
                gap = margin(scores, top)
                trigger = method == "fixed_blip" or (
                    method == "adaptive_blip" and gap < self.selection["gate"][group]["threshold"]
                )
                timings["gate_ms"] = (perf_counter() - step) * 1000
                if trigger:
                    step = perf_counter()
                    called = len(top)
                    if is_image:
                        vision = self.blip.image_features([image]).expand(called, -1, -1)
                        captions = [self.captions[index.ids[i]].text for i in top]
                    else:
                        positions = self.blip.torch.as_tensor(top, device=self.blip.device)
                        vision = self.vision[positions]
                        captions = [text] * called
                    top = rerank_prefix(top, self.blip.score(captions, vision))
                    timings["itm_ms"] = (perf_counter() - step) * 1000
                result = [index.ids[i] for i in top]
        timings["total_ms"] = (perf_counter() - started) * 1000
        return {
            "group": group,
            "query_id": query,
            "method": method,
            "clip_margin": gap,
            "reranked_pairs": called,
            "top10": result,
            **timings,
        }


def summarize(rows: list[dict]) -> dict:
    timings = {}
    for field in TIMINGS:
        values = [row[field] for row in rows]
        timings[field] = {
            "mean": fmean(values),
            "p50": quantile(values, 0.5),
            "p95": quantile(values, 0.95),
        }
    calls = sum(row["reranked_pairs"] > 0 for row in rows)
    return {
        "queries": len(rows),
        "calls": calls,
        "call_rate": calls / len(rows),
        "pairs": sum(row["reranked_pairs"] for row in rows),
        **timings,
    }


def run(args) -> None:
    started = perf_counter()
    timestamp = utc_now()
    config, binding, selection, dataset = open_run(
        args.protocol, args.data_root, "test", args.selection
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    context = OnlineQueries(args, config, dataset, selection)
    names = ["clip", "fixed_blip", "adaptive_blip"] if context.blip else ["clip"]
    all_captions = context.gallery.captions.ids
    proxy_captions = [
        key
        for key in all_captions
        if context.captions[key].ordinal != 0
        and metadata_key(context.captions[key].text) not in context.metadata.keys
    ]
    groups = (
        ("t2i", all_captions, names),
        ("i2t", context.gallery.images.ids, names),
        ("metadata_t2i", proxy_captions, ["clip", "bm25", "rrf", "minmax"]),
    )
    timing = config["timing"]
    metrics = {}
    raw = args.output_dir / "online.jsonl"
    with raw.open("x", encoding="utf-8", newline="\n") as stream:
        for group, query_ids, methods in groups:
            prng = random.Random(config["seed"])
            count, warmup_count = timing["queries_per_group"], timing["warmups_per_method"]
            selected = prng.sample(list(query_ids), count + warmup_count)
            warmups, measured = selected[:warmup_count], selected[warmup_count:]
            for query in warmups:
                for method in methods:
                    context.query(group, query, method)
            by_method = {method: [] for method in methods}
            for i, query in enumerate(measured):
                rotate = i % len(methods)
                for method in methods[rotate:] + methods[:rotate]:
                    row = context.query(group, query, method)
                    by_method[method].append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            metrics[group] = {method: summarize(rows) for method, rows in by_method.items()}
            print(f"{group}: {len(measured)} measured queries per method", flush=True)
    write_json(
        args.output_dir / "online.json",
        {
            "split": "test",
            "dataset_fingerprint": dataset.fingerprint,
            "binding": binding,
            "selection_sha256": sha256_file(args.selection),
            "argv": sys.argv,
            "started_utc": timestamp,
            "runtime_seconds": perf_counter() - started,
            "environment": context.clip.info,
            "offline": context.offline,
            "timing_protocol": timing,
            "metrics": metrics,
            "online_sha256": sha256_file(raw),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
