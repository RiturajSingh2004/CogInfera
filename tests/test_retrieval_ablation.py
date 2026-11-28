"""Tests for the 4-way RAG retrieval ablation pipeline (Project 12)."""

from evals.beir_loader import load_beir_dataset
from evals.retrieval_ablation import run_ablation


def test_smoke_ablation_pipeline():
    ds = load_beir_dataset("smoke")
    assert len(ds.corpus) == 20
    assert len(ds.queries) == 10

    report, markdown = run_ablation(ds, k=10, candidate_k=15, lightweight=True)

    assert report["dataset"] == "smoke"
    assert set(report["methods"].keys()) == {"bm25", "dense", "hybrid", "hybrid_rerank"}
    for m in report["methods"].values():
        assert 0.0 <= m["recall@10"] <= 1.0
        assert 0.0 <= m["ndcg@10"] <= 1.0
        assert m["latency_p50_ms"] >= 0.0

    # Smoke benchmark should achieve strong recall on hybrid_rerank
    assert report["methods"]["hybrid_rerank"]["recall@10"] >= 0.70
    assert "Paired Statistical Significance Tests" in markdown
    assert "hybrid_rerank_vs_bm25_ndcg@10" in report["significance"]
