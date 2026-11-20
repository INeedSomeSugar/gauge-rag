from pathlib import Path

import numpy as np
import pytest

from app.multimodal.data import Caption, Dataset, ImageItem
from app.multimodal.index import ExactIndex, Gallery
from app.multimodal.metrics import ranking_metrics
from app.multimodal.retrieval import Hit, minmax, rerank_prefix, rrf
from scripts.multimodal.evaluate import choose_gate, exact_rankings, metadata_rows
from scripts.multimodal.protocol import DEFAULT_PROTOCOL, open_run, read_json, write_json


def test_recall_any_positive_and_truncated_mrr_ndcg():
    rows = [
        {"gold": ["p", "q"], "rankings": {"test": ["n", "p", "q"]}},
        {"gold": ["x"], "rankings": {"test": ["z"]}},
    ]
    metrics = ranking_metrics(rows, "test", [1, 2, 3])
    assert metrics["recall"] == {"1": 0, "2": 0.5, "3": 0.5}
    assert metrics["mrr@3"] == 0.25
    ideal = 1 + 1 / np.log2(3)
    assert metrics["ndcg@3"] == pytest.approx((1 / np.log2(3) + 0.5) / (2 * ideal))


def test_rrf_and_normalized_score_fusion_with_empty_or_constant_branch():
    dense = [Hit("a", 0.5), Hit("b", 0.4), Hit("c", 0.3)]
    sparse = [Hit("b", 900), Hit("d", 900)]
    assert [hit.id for hit in rrf(dense, sparse, 60)] == ["b", "a", "d", "c"]
    assert [hit.id for hit in minmax(dense, sparse, 0.75)] == ["b", "d", "a", "c"]
    assert minmax(dense, [], 0.75) == dense
    with pytest.raises(ValueError, match="weight"):
        minmax(dense, sparse, 1.0)


def test_reranking_is_stable_and_affects_only_the_candidate_prefix():
    order = np.array([4, 0, 2, 1])
    assert rerank_prefix(order, np.array([-2.5, 0.2, 0.2])).tolist() == [0, 2, 4, 1]
    with pytest.raises(ValueError, match="finite"):
        rerank_prefix(order, np.array([float("inf")]))


def test_gate_grid_maximizes_hits_and_breaks_ties_by_fewer_calls():
    rows = []
    for i in range(10):
        rows.append(
            {
                "clip_margin": i / 10,
                "gold": ["goal"],
                "rankings": {
                    "clip": ["x"],
                    "fixed_blip": ["goal"] if i < 2 else ["x"],
                },
            }
        )
    chosen, alternatives = choose_gate(rows, [0.1, 0.2, 0.3, 0.5])
    assert chosen == {"fraction": 0.2, "threshold": 0.2, "r1_hits": 2, "calls": 2, "queries": 10}
    assert alternatives[-1]["calls"] == 5


def test_metadata_evaluation_drops_all_exact_metadata_matches():
    names = ("a.jpg", "b.jpg")
    texts = (("a pink dress", "a little girl"), ("a jumping dog", "A pink dress!", "a puppy"))
    images = tuple(
        ImageItem(
            name,
            Path(name),
            "",
            tuple(Caption(f"{name}#{i}", name, i, s) for i, s in enumerate(rows)),
        )
        for name, rows in zip(names, texts, strict=True)
    )
    data = Dataset("validation", images, {})
    gallery = Gallery(
        ExactIndex(names, np.eye(2, dtype=np.float32)),
        ExactIndex(
            tuple(cap.id for cap in data.captions), np.eye(2, dtype=np.float32)[[0, 0, 1, 1, 1]]
        ),
        {},
    )
    config = read_json(DEFAULT_PROTOCOL)
    t2i, i2t = exact_rankings(data, gallery, config["fusion_depth"])
    assert i2t.gold == [["a.jpg#0", "a.jpg#1"], ["b.jpg#0", "b.jpg#1", "b.jpg#2"]]
    rows, info = metadata_rows(data, gallery, t2i, config, None)
    assert [row["query_id"] for row in rows] == ["a.jpg#1", "b.jpg#2"]
    assert info["excluded_exact_metadata_matches"] == 1
    assert len(info["trials"]) == 3


def test_test_split_requires_a_matching_validation_policy_before_loading_data(tmp_path):
    with pytest.raises(ValueError, match="frozen validation"):
        open_run(DEFAULT_PROTOCOL, tmp_path, "test", None)
    bad = tmp_path / "selection.json"
    write_json(bad, {"selection_split": "validation", "binding": {}})
    with pytest.raises(ValueError, match="changed after validation"):
        open_run(DEFAULT_PROTOCOL, tmp_path, "test", bad)
