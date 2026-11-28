"""
CogInfera v2 — Retrieval Evaluation Metrics & Statistical Significance Tests

Implements Project 12 metrics:
  - Recall@K
  - nDCG@K (supports graded BEIR qrels)
  - MRR@K
  - Bootstrap 95% confidence intervals
  - Paired t-test and Wilcoxon signed-rank test across queries
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from scipy import stats


def recall_at_k(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, float],
    k: int = 10,
) -> float:
    """Compute Recall@K for a single query."""
    relevant = {doc_id for doc_id, rel in qrels.items() if rel > 0}
    if not relevant:
        return 0.0
    top_k = list(retrieved_ids)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, float],
    k: int = 10,
) -> float:
    """Compute nDCG@K (with exponential gains) for a single query."""
    top_k = list(retrieved_ids)[:k]
    dcg = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        rel = float(qrels.get(doc_id, 0.0))
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1)

    ideal_rels = sorted((float(r) for r in qrels.values() if r > 0), reverse=True)[:k]
    if not ideal_rels:
        return 0.0
    idcg = sum((2.0**rel - 1.0) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(
    retrieved_ids: Sequence[str],
    qrels: Mapping[str, float],
    k: int = 10,
) -> float:
    """Compute Reciprocal Rank@K for a single query."""
    for rank, doc_id in enumerate(list(retrieved_ids)[:k], start=1):
        if qrels.get(doc_id, 0.0) > 0:
            return 1.0 / rank
    return 0.0


def bootstrap_ci(
    values: Sequence[float],
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (0.0, 0.0)
    if arr.size == 1 or np.allclose(arr, arr[0]):
        val = float(arr[0])
        return (val, val)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_bootstrap, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return (float(low), float(high))


def evaluate_ranking(
    run_results: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
    k: int = 10,
) -> dict:
    """Evaluate a retrieval run across all queries present in qrels."""
    query_ids = sorted(qrels.keys())
    per_query_recall: dict[str, float] = {}
    per_query_ndcg: dict[str, float] = {}
    per_query_mrr: dict[str, float] = {}

    for qid in query_ids:
        retrieved = run_results.get(qid, [])
        rel_map = qrels[qid]
        per_query_recall[qid] = recall_at_k(retrieved, rel_map, k=k)
        per_query_ndcg[qid] = ndcg_at_k(retrieved, rel_map, k=k)
        per_query_mrr[qid] = mrr_at_k(retrieved, rel_map, k=k)

    recalls = [per_query_recall[q] for q in query_ids]
    ndcgs = [per_query_ndcg[q] for q in query_ids]
    mrrs = [per_query_mrr[q] for q in query_ids]

    return {
        "k": k,
        "num_queries": len(query_ids),
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"recall@{k}_ci95": bootstrap_ci(recalls),
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"ndcg@{k}_ci95": bootstrap_ci(ndcgs),
        f"mrr@{k}": float(np.mean(mrrs)) if mrrs else 0.0,
        "per_query": {
            "recall": per_query_recall,
            "ndcg": per_query_ndcg,
            "mrr": per_query_mrr,
        },
    }


def paired_significance_test(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict:
    """Compare system B against baseline system A across paired queries.

    Positive `mean_diff` means system B outperforms system A.
    """
    common_qids = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    if not common_qids:
        return {
            "n_queries": 0,
            "mean_a": 0.0,
            "mean_b": 0.0,
            "mean_diff": 0.0,
            "diff_ci95": (0.0, 0.0),
            "t_stat": 0.0,
            "t_pvalue": 1.0,
            "wilcoxon_stat": 0.0,
            "wilcoxon_pvalue": 1.0,
            "significant_05": False,
        }

    arr_a = np.asarray([scores_a[q] for q in common_qids], dtype=np.float64)
    arr_b = np.asarray([scores_b[q] for q in common_qids], dtype=np.float64)
    diffs = arr_b - arr_a

    if np.allclose(diffs, 0.0):
        t_stat, t_p = 0.0, 1.0
        w_stat, w_p = 0.0, 1.0
    else:
        t_res = stats.ttest_rel(arr_b, arr_a)
        t_stat = float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0
        t_p = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
        try:
            w_res = stats.wilcoxon(arr_b, arr_a, zero_method="wilcox")
            w_stat = float(w_res.statistic) if np.isfinite(w_res.statistic) else 0.0
            w_p = float(w_res.pvalue) if np.isfinite(w_res.pvalue) else 1.0
        except ValueError:
            w_stat, w_p = 0.0, 1.0

    return {
        "n_queries": len(common_qids),
        "mean_a": float(arr_a.mean()),
        "mean_b": float(arr_b.mean()),
        "mean_diff": float(diffs.mean()),
        "diff_ci95": bootstrap_ci(diffs, n_bootstrap=n_bootstrap, seed=seed),
        "t_stat": t_stat,
        "t_pvalue": t_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": w_p,
        "significant_05": bool(t_p < 0.05),
    }
