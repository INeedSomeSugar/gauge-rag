"""Candidate ranking, metadata fusion and top-prefix ITM reranking."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.domain import Chunk
from app.multimodal.data import Dataset
from app.rank_fusion import reciprocal_rank_scores
from app.retrieval import BM25Retriever
from app.tokenization import tokenize


@dataclass(frozen=True)
class Hit:
    id: str
    score: float


def metadata_key(text: str) -> tuple[str, ...]:
    return tuple(tokenize(text))


class MetadataIndex:
    def __init__(self, dataset: Dataset):
        self.keys = {metadata_key(image.captions[0].text) for image in dataset.images}
        self.bm25 = BM25Retriever()
        self.bm25.index(
            [
                Chunk(
                    id=item.id,
                    document_id=item.id,
                    source=item.id,
                    text=item.captions[0].text,
                    start_char=0,
                    end_char=len(item.captions[0].text),
                )
                for item in dataset.images
            ]
        )

    def search(self, query: str, depth: int) -> list[Hit]:
        return [Hit(hit.chunk.id, hit.score) for hit in self.bm25.search(query, depth)]


def rrf(dense: list[Hit], sparse: list[Hit], k: int) -> list[Hit]:
    scores = reciprocal_rank_scores(
        [
            (((hit.id, rank) for rank, hit in enumerate(branch, 1)), 1.0)
            for branch in (dense, sparse)
        ],
        k=k,
    )
    return [
        Hit(item, scores[item]) for item in sorted(scores, key=scores.__getitem__, reverse=True)
    ]


def _minmax(hits: list[Hit]) -> dict[str, float]:
    if not hits:
        return {}
    low = min(hit.score for hit in hits)
    high = max(hit.score for hit in hits)
    return {hit.id: ((hit.score - low) / (high - low) if high > low else 1.0) for hit in hits}


def minmax(dense: list[Hit], sparse: list[Hit], bm25_weight: float) -> list[Hit]:
    if not 0 < bm25_weight < 1:
        raise ValueError("The BM25 weight must be strictly between 0 and 1")
    if not sparse:
        return dense
    visual, lexical = _minmax(dense), _minmax(sparse)
    union = dict.fromkeys((*visual, *lexical))
    scores = {
        item: (1 - bm25_weight) * visual.get(item, 0) + bm25_weight * lexical.get(item, 0)
        for item in union
    }
    return [
        Hit(item, scores[item]) for item in sorted(scores, key=scores.__getitem__, reverse=True)
    ]


def margin(scores: np.ndarray, order: np.ndarray) -> float:
    return float(scores[order[0]] - scores[order[1]]) if len(order) >= 2 else math.inf


def rerank_prefix(order: np.ndarray, logits: np.ndarray) -> np.ndarray:
    if len(logits) > len(order) or not np.isfinite(logits).all():
        raise ValueError("Expected finite ITM scores aligned to the ranking prefix")
    return np.concatenate((order[np.argsort(-logits, kind="stable")], order[len(logits) :]))
