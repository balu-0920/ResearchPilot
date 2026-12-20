import math

import pytest

from app.services.evaluation import retrieval_metrics as m


def test_precision_recall_hit():
    ranked, rel = ["a", "x", "b", "y"], {"a", "b", "c"}
    assert m.precision_at_k(ranked, rel, 2) == 0.5
    assert m.precision_at_k(ranked, rel, 4) == 0.5
    assert m.recall_at_k(ranked, rel, 3) == pytest.approx(2 / 3)
    assert m.recall_at_k(ranked, set(), 3) is None
    assert m.hit_at_k(ranked, rel, 1) == 1.0 and m.hit_at_k(["x", "y"], rel, 2) == 0.0
    assert m.precision_at_k([], rel, 3) == 0.0


def test_reciprocal_rank_and_ap():
    assert m.reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(["x"], {"a"}) == 0.0
    # relevant at ranks 1 and 3 of 2 relevant: (1/1 + 2/3) / 2
    assert m.average_precision(["a", "x", "b"], {"a", "b"}) == pytest.approx((1 + 2 / 3) / 2)
    assert m.average_precision(["a"], set()) is None
    # a duplicate of a relevant id is not counted twice
    assert m.average_precision(["a", "a"], {"a"}) == pytest.approx(1.0)


def test_ndcg():
    assert m.ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)
    expected = (1 / math.log2(3)) / 1.0  # only relevant item at rank 2, ideal puts it at rank 1
    assert m.ndcg_at_k(["x", "a"], {"a"}, 5) == pytest.approx(expected)
    assert m.ndcg_at_k(["x"], {"a"}, 5) == 0.0
    assert m.ndcg_at_k(["a"], set(), 5) is None


def test_mean_skips_none_and_ranking_metrics_keys():
    assert m.mean([1, None, 3]) == 2 and m.mean([None]) is None
    keys = m.ranking_metrics(["a"], {"a"}, 5)
    assert {"precision@5", "recall@5", "ap", "rr", "ndcg@5", "hit@5"} <= set(keys)


def test_context_metrics():
    assert m.context_precision([True, False, True]) == pytest.approx((1 + 2 / 3) / 2)
    assert m.context_precision([False, False]) == 0.0
    assert m.context_relevance([True, False, False, True]) == 0.5 and m.context_relevance([]) == 0.0
    assert m.evidence_recall(["The token is valid for 15 minutes."], ["valid for 15 minutes", "bcrypt"]) == 0.5
    assert m.evidence_recall(["x"], []) is None


def test_diversity_and_duplicates():
    assert m.diversity([("a", "t1"), ("a", "t2"), ("b", "t3")]) == pytest.approx(2 / 3)
    assert m.diversity([]) == 0.0
    same = "reciprocal rank fusion merges ranked lists using position only"
    assert m.duplicate_rate([same, same + " today", "bcrypt hashes passwords"]) == pytest.approx(1 / 3)
    assert m.duplicate_rate(["one"]) == 0.0
