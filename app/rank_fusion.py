"""Rank fusion over shared candidate identities."""

from collections.abc import Iterable
from typing import TypeVar

CandidateID = TypeVar("CandidateID")


def reciprocal_rank_scores(
    branches: Iterable[tuple[Iterable[tuple[CandidateID, int]], float]],
    *,
    k: int,
) -> dict[CandidateID, float]:
    scores: dict[CandidateID, float] = {}
    for rankings, weight in branches:
        for candidate_id, rank in rankings:
            scores[candidate_id] = scores.get(candidate_id, 0.0) + weight / (k + rank)
    return scores
