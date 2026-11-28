"""Unit tests for evals/metrics.py (Recall@K, nDCG@K, MRR@K, significance)."""

import math

from evals.metrics import (
    evaluate_ranking,
    mrr_at_k,
    ndcg_at_k,
    paired_significance_test,
    recall_at_k,
)


def test_recall_ndcg_mrr_perfect_ranking():
    qrels = {"d1": 2.0, "d2": 1.0}
    retrieved = ["d1", "d2", "d3"]

    assert recall_at_k(retrieved, qrels, k=10) == 1.0
    assert math.isclose(ndcg_at_k(retrieved, qrels, k=10), 1.0, rel_tol=1e-6)
    assert mrr_at_k(retrieved, qrels, k=10) == 1.0


def test_recall_ndcg_mrr_partial_ranking():
    qrels = {"d1": 2.0, "d2": 1.0}
    retrieved = ["d9", "d2", "d8"]

    assert recall_at_k(retrieved, qrels, k=10) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, qrels, k=10) < 1.0
    assert mrr_at_k(retrieved, qrels, k=10) == 0.5


def test_evaluate_ranking_and_paired_significance():
    qrels = {f"q{i}": {f"d{i}": 2.0} for i in range(10)}
    run_a = {f"q{i}": ["wrong1", "wrong2", f"d{i}"] for i in range(10)}
    run_b = {f"q{i}": [f"d{i}", "wrong1", "wrong2"] for i in range(10)}

    ev_a = evaluate_ranking(run_a, qrels, k=10)
    ev_b = evaluate_ranking(run_b, qrels, k=10)

    assert ev_b["ndcg@10"] > ev_a["ndcg@10"]
    sig = paired_significance_test(ev_a["per_query"]["ndcg"], ev_b["per_query"]["ndcg"])
    assert sig["mean_diff"] > 0.4
    assert sig["significant_05"] is True
    assert sig["t_pvalue"] < 0.01
