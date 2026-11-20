"""Retrieval metrics with one or several positive candidate IDs."""

from __future__ import annotations

import math
from statistics import fmean


def ranking_metrics(rows: list[dict], method: str, cutoffs: list[int]) -> dict:
    largest = max(cutoffs)
    rr, ndcg = [], []
    matches = {k: 0 for k in cutoffs}
    for row in rows:
        gold = set(row["gold"])
        order = row["rankings"][method][:largest]
        if not gold or len(set(order)) != len(order):
            raise ValueError("Expected nonempty relevance labels and unique ranked IDs")
        positions = [rank for rank, item in enumerate(order, 1) if item in gold]
        first = positions[0] if positions else math.inf
        for k in cutoffs:
            matches[k] += int(first <= k)
        rr.append(1 / first)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(gold), largest) + 1))
        ndcg.append(sum(1 / math.log2(rank + 1) for rank in positions) / ideal)
    return {
        "queries": len(rows),
        "hits": {str(k): count for k, count in matches.items()},
        "recall": {str(k): count / len(rows) for k, count in matches.items()},
        f"mrr@{largest}": fmean(rr),
        f"ndcg@{largest}": fmean(ndcg),
    }
