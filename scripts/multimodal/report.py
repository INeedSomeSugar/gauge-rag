"""Recompute the reported measurements from frozen raw quality and timing records."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.local_embeddings import sha256_file
from app.multimodal.metrics import ranking_metrics
from scripts.multimodal.benchmark import summarize
from scripts.multimodal.protocol import read_json, write_json

QUALITY_LABELS = {
    "clip": "CLIP",
    "fixed_blip": "固定 BLIP",
    "adaptive_blip": "按需 BLIP",
    "random_same_budget": "同预算随机门控",
    "bm25": "BM25",
    "rrf": "CLIP + BM25 RRF",
    "minmax": "CLIP + BM25 min-max",
}
GROUP_LABELS = {"t2i": "文搜图", "i2t": "图搜文", "metadata_t2i": "带描述的文搜图"}


def load_quality(directory: Path) -> tuple[dict, dict[str, list[dict]]]:
    summary = read_json(directory / "quality.json")
    raw = directory / "rankings.jsonl.gz"
    if sha256_file(raw) != summary["rankings_sha256"]:
        raise ValueError(f"Quality record checksum mismatch: {raw}")
    groups = defaultdict(list)
    with gzip.open(raw, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            groups[row["group"]].append(row)
    if groups.keys() != summary["metrics"].keys():
        raise ValueError("Reported quality groups differ from the raw record")
    for name, rows in groups.items():
        if len({row["query_id"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate query: {name}")
        for method, recorded in summary["metrics"][name].items():
            fresh = ranking_metrics(rows, method, summary["config"]["recall_k"])
            if any(value != recorded[key] for key, value in fresh.items()):
                raise ValueError(f"Quality metric mismatch: {name}/{method}")
            if "rerank_queries" in recorded:
                calls = sum(row["calls"][method] for row in rows)
                if calls != recorded["rerank_queries"] or calls * 10 != recorded["rerank_pairs"]:
                    raise ValueError(f"Rerank call mismatch: {name}/{method}")
    return summary, groups


def load_timing(directory: Path) -> tuple[dict, dict[tuple[str, str], list[dict]]]:
    summary = read_json(directory / "online.json")
    raw = directory / "online.jsonl"
    if sha256_file(raw) != summary["online_sha256"]:
        raise ValueError("Timing record checksum mismatch")
    groups = defaultdict(list)
    with raw.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            groups[row["group"], row["method"]].append(row)
    expected = {(g, method) for g, methods in summary["metrics"].items() for method in methods}
    if groups.keys() != expected:
        raise ValueError("Reported timing groups differ from the raw record")
    for (group, method), rows in groups.items():
        if summarize(rows) != summary["metrics"][group][method]:
            raise ValueError(f"Timing metric mismatch: {group}/{method}")
        baseline_ids = {row["query_id"] for row in groups[group, "clip"]}
        if len(rows) != len(baseline_ids) or {row["query_id"] for row in rows} != baseline_ids:
            raise ValueError(f"Unpaired timing queries: {group}/{method}")
    return summary, groups


def first_hit(row: dict, method: str) -> bool:
    return bool(set(row["gold"]).intersection(row["rankings"][method][:1]))


def paired_r1(rows: list[dict], new: str, base: str, seed: int, replicates: int) -> dict:
    cluster = defaultdict(list)
    for row in rows:
        cluster[row["image_id"]].append(int(first_hit(row, new)) - int(first_hit(row, base)))
    sums = np.array([sum(group) for group in cluster.values()])
    counts = np.array([len(group) for group in cluster.values()])
    sample = np.random.default_rng(seed).integers(0, len(cluster), size=(replicates, len(cluster)))
    deltas = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
    lower, upper = np.quantile(deltas, [0.025, 0.975])
    return {
        "method": new,
        "baseline": base,
        "clusters": len(cluster),
        "delta": float(sums.sum() / counts.sum()),
        "ci95": [float(lower), float(upper)],
        "improved": sum(first_hit(row, new) and not first_hit(row, base) for row in rows),
        "degraded": sum(first_hit(row, base) and not first_hit(row, new) for row in rows),
    }


def paired_cases(groups: dict[str, list[dict]]) -> dict:
    cases = {}
    for group in ("t2i", "i2t"):
        if "fixed_blip" not in groups[group][0]["rankings"]:
            continue
        examples = {
            "fixed_repairs": lambda row: (
                first_hit(row, "fixed_blip") and not first_hit(row, "clip")
            ),
            "fixed_harms": lambda row: first_hit(row, "clip") and not first_hit(row, "fixed_blip"),
            "gate_skips_repair": lambda row: (
                first_hit(row, "fixed_blip")
                and not first_hit(row, "clip")
                and not row["calls"]["adaptive_blip"]
            ),
            "candidate_miss": lambda row: (
                not set(row["gold"]).intersection(row["rankings"]["clip"])
            ),
        }
        cases[group] = {
            key: next((row for row in groups[group] if choose(row)), None)
            for key, choose in examples.items()
        }
    return cases


def table_name(key: str) -> str:
    if key.startswith("minmax_"):
        return f"min-max（BM25 权重 {key.removeprefix('minmax_')}）"
    return QUALITY_LABELS[key]


def quality_table(lines: list[str], run: dict) -> None:
    for group, methods in run["metrics"].items():
        lines.extend(
            [
                f"### {GROUP_LABELS[group]}",
                "",
                "| 方法 | 查询数 | R@1 | R@5 | R@10 | MRR@10 | NDCG@10 | ITM 调用 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for method, scores in methods.items():
            if (method == "minmax" and run["split"] == "validation") or (
                method.startswith("minmax_") and run["split"] == "test"
            ):
                continue
            recall = " | ".join(f"{scores['recall'][k]:.2%}" for k in ("1", "5", "10"))
            calls = scores.get("rerank_queries", "—")
            lines.append(
                f"| {table_name(method)} | {scores['queries']} | {recall} | "
                f"{scores['mrr@10']:.4f} | {scores['ndcg@10']:.4f} | {calls} |"
            )
        lines.append("")


def render_report(validation: dict, test: dict, timing: dict, intervals: dict) -> str:
    lines = [
        "# Flickr8k 双向检索实测结果",
        "",
        "## 独立测试集",
        "",
        f"候选集包含 {test['images']:,} 张图和 {test['captions']:,} 条 Caption。"
        f"带描述文搜图移除了 {test['fusion']['excluded_exact_metadata_matches']} 条与图库元数据分词完全一致的查询。",
        "",
    ]
    quality_table(lines, test)
    lines.extend(
        [
            "## 测试集的配对 R@1 差值",
            "",
            "按图片聚类进行有放回的配对抽样，保留同图 Caption 的相关性。差值和 95% 百分位区间单位均为百分点。",
            "",
            "| 组 | 对比 | 差值 | 95% 区间 | 命中改善 / 退化条数 |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for group, comparisons in intervals.items():
        for row in comparisons:
            low, high = row["ci95"]
            lines.append(
                f"| {GROUP_LABELS[group]} | {table_name(row['method'])} − {table_name(row['baseline'])} "
                f"| {100 * row['delta']:+.2f} | [{low * 100:+.2f}, {high * 100:+.2f}] "
                f"| {row['improved']} / {row['degraded']} |"
            )
    lines.extend(
        [
            "",
            "## 在线计时",
            "",
            "每组各方法单查询串行运行。单位为毫秒。ITM 列均值含跳过时的零耗时。",
            "",
            "| 组 | 方法 | n | 平均 | P50 | P95 | CLIP 编码均值 | 精确向量检索均值 | ITM 均值 | 调用数 / 图文对 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for group, methods in timing["metrics"].items():
        for method, metrics in methods.items():
            total = metrics["total_ms"]
            lines.append(
                f"| {GROUP_LABELS[group]} | {table_name(method)} | {metrics['queries']} | "
                f"{total['mean']:.2f} | {total['p50']:.2f} | {total['p95']:.2f} | "
                f"{metrics['clip_ms']['mean']:.2f} | {metrics['vector_ms']['mean']:.3f} | "
                f"{metrics['itm_ms']['mean']:.2f} | {metrics['calls']} / {metrics['pairs']} |"
            )
    lines.extend(["", "## 验证集", ""])
    quality_table(lines, validation)
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Recompute the saved analysis and report and verify them in place without writing.",
    )
    args = parser.parse_args()
    root = args.run_root
    validation, _ = load_quality(root / "validation")
    test, groups = load_quality(root / "test")
    timing, _ = load_timing(root / "timing")
    selection_path = root / "validation" / "selection.json"
    selection = read_json(selection_path)
    selection_hash = sha256_file(selection_path)
    if (
        test["selection_sha256"] != selection_hash
        or timing["selection_sha256"] != selection_hash
        or timing["dataset_fingerprint"] != test["dataset_fingerprint"]
        or selection["validation_quality_sha256"] != sha256_file(root / "validation/quality.json")
    ):
        raise ValueError("Validation, test or timing identities differ")
    config = test["config"]
    intervals = {}
    for group, rows in groups.items():
        if group == "metadata_t2i":
            comparisons = [(method, "clip") for method in ("bm25", "rrf", "minmax")]
        elif selection["with_blip"]:
            comparisons = [
                ("fixed_blip", "clip"),
                ("adaptive_blip", "clip"),
                ("adaptive_blip", "fixed_blip"),
                ("adaptive_blip", "random_same_budget"),
            ]
        else:
            continue
        intervals[group] = [
            paired_r1(
                rows,
                method,
                baseline,
                config["seed"],
                config["uncertainty"]["bootstrap_replicates"],
            )
            for method, baseline in comparisons
        ]
    analysis = {
        "selection_sha256": selection_hash,
        "test_rankings_sha256": test["rankings_sha256"],
        "timing_sha256": timing["online_sha256"],
        "paired_r1": intervals,
        "examples": paired_cases(groups),
    }
    report = render_report(validation, test, timing, intervals)
    if args.check:
        if read_json(root / "analysis.json") != analysis:
            raise SystemExit("Saved analysis.json differs from the raw records.")
        if (root / "RESULTS.md").read_text(encoding="utf-8") != report:
            raise SystemExit("Saved RESULTS.md differs from the raw records.")
        print("Verified validation and test rankings, gate counts, timing, analysis and RESULTS.md.")
        return

    write_json(root / "analysis.json", analysis)
    with (root / "RESULTS.md").open("x", encoding="utf-8") as stream:
        stream.write(report)


if __name__ == "__main__":
    main()
