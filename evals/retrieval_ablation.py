"""
CogInfera v2 — RAG Retrieval Ablation Benchmark (Project 12 + Project 14)

Compares four retrieval pipelines on a BEIR subset (or built-in `smoke` set):
  1. bm25           — SparseSearch (BM25Okapi)
  2. dense          — DenseSearch (FAISS IndexFlatIP + Embedder)
  3. hybrid         — Dense + Sparse merged with Reciprocal Rank Fusion (RRF)
  4. hybrid_rerank  — Hybrid + Cross-Encoder Reranker

Measures Recall@K, nDCG@K, MRR@K, p50/p95 query latency, 95% bootstrap CIs,
and paired statistical significance tests (paired t-test & Wilcoxon).

Usage:
  # Fast offline smoke run (no large model downloads, ideal for CI):
  python -m evals.retrieval_ablation --dataset smoke --lightweight --log-mlflow

  # Full BEIR SciFact ablation with BGE + Cross-Encoder:
  python -m evals.retrieval_ablation --dataset scifact --max-queries 100 --log-mlflow
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from datetime import UTC, datetime

import numpy as np

import config
from evals.beir_loader import RetrievalDataset, load_beir_dataset
from evals.metrics import evaluate_ranking, paired_significance_test
from evals.mlflow_tracker import _git_commit_sha, log_ablation_to_mlflow, save_eval_history
from retrieval.dense_search import DenseSearch
from retrieval.hybrid import HybridRetriever
from retrieval.sparse_search import SparseSearch


class LightweightEmbedder:
    """Deterministic feature-hashing embedder for fast offline/CI testing."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"\w+", text.lower())
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class LightweightReranker:
    """Deterministic lexical+bigram overlap reranker for fast offline/CI testing."""

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"\w+", text.lower()))

    @staticmethod
    def _bigrams(text: str) -> set[tuple[str, str]]:
        toks = re.findall(r"\w+", text.lower())
        return set(zip(toks, toks[1:], strict=False))

    def rerank(self, query: str, chunks: list[dict], top_k: int = 10) -> list[dict]:
        q_toks = self._tokens(query)
        q_bi = self._bigrams(query)
        scored = []
        for c in chunks:
            c_copy = c.copy()
            c_toks = self._tokens(c_copy["text"])
            c_bi = self._bigrams(c_copy["text"])
            overlap = len(q_toks & c_toks) / max(len(q_toks), 1)
            bi_overlap = len(q_bi & c_bi) / max(len(q_bi), 1)
            rrf_prior = float(c_copy.get("rrf_score", 0.0))
            c_copy["rerank_score"] = overlap + 0.5 * bi_overlap + 10.0 * rrf_prior
            scored.append(c_copy)
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k]


def _corpus_to_chunks(dataset: RetrievalDataset) -> list[dict]:
    chunks = []
    for pos, (doc_id, entry) in enumerate(dataset.corpus.items()):
        title = entry.get("title", "").strip()
        text = entry.get("text", "").strip()
        full_text = f"{title}. {text}" if title else text
        chunks.append(
            {
                "doc_id": doc_id,
                "document": doc_id,
                "position": pos,
                "text": full_text,
            }
        )
    return chunks


def run_ablation(
    dataset: RetrievalDataset,
    k: int = 10,
    candidate_k: int = 20,
    lightweight: bool = False,
) -> tuple[dict, str]:
    """Execute the 4-way retrieval ablation and return (report_dict, markdown_table)."""
    chunks = _corpus_to_chunks(dataset)

    if lightweight:
        embedder = LightweightEmbedder()
        reranker = LightweightReranker()
        emb_name = "lightweight-hashing-256d"
        rerank_name = "lightweight-lexical-bigram"
    else:
        from ingestion.embedder import Embedder
        from retrieval.reranker import Reranker

        embedder = Embedder()
        reranker = Reranker()
        emb_name = config.EMBEDDING_MODEL
        rerank_name = config.RERANKER_MODEL

    dense = DenseSearch()
    sparse = SparseSearch()

    # Index corpus
    texts = [c["text"] for c in chunks]
    embeddings = embedder.embed(texts)
    dense.build_index(embeddings.astype(np.float32), chunks)
    sparse.build_index(chunks)

    runs: dict[str, dict[str, list[str]]] = {
        "bm25": {},
        "dense": {},
        "hybrid": {},
        "hybrid_rerank": {},
    }
    latencies_ms: dict[str, list[float]] = {m: [] for m in runs}

    for qid, qtext in dataset.queries.items():
        # 1. BM25
        t0 = time.perf_counter()
        sp_res = sparse.search(qtext, top_k=candidate_k)
        t_sp = (time.perf_counter() - t0) * 1000.0
        runs["bm25"][qid] = [c["doc_id"] for c in sp_res[:k]]
        latencies_ms["bm25"].append(t_sp)

        # 2. Dense
        t0 = time.perf_counter()
        q_emb = embedder.embed_query(qtext)
        dn_res = dense.search(q_emb, top_k=candidate_k)
        t_dn = (time.perf_counter() - t0) * 1000.0
        runs["dense"][qid] = [c["doc_id"] for c in dn_res[:k]]
        latencies_ms["dense"].append(t_dn)

        # 3. Hybrid (RRF)
        t0 = time.perf_counter()
        hyb_res = HybridRetriever._reciprocal_rank_fusion(dn_res, sp_res, k=config.RRF_K)
        t_rrf = (time.perf_counter() - t0) * 1000.0
        runs["hybrid"][qid] = [c["doc_id"] for c in hyb_res[:k]]
        latencies_ms["hybrid"].append(t_sp + t_dn + t_rrf)

        # 4. Hybrid + Rerank
        t0 = time.perf_counter()
        reranked = reranker.rerank(qtext, hyb_res[:candidate_k], top_k=k)
        t_rr = (time.perf_counter() - t0) * 1000.0
        runs["hybrid_rerank"][qid] = [c["doc_id"] for c in reranked[:k]]
        latencies_ms["hybrid_rerank"].append(t_sp + t_dn + t_rrf + t_rr)

    method_metrics: dict[str, dict] = {}
    per_query_store: dict[str, dict] = {}

    for method, run_map in runs.items():
        ev = evaluate_ranking(run_map, dataset.qrels, k=k)
        per_query_store[method] = ev.pop("per_query")
        lats = np.asarray(latencies_ms[method], dtype=np.float64)
        ev["latency_p50_ms"] = float(np.percentile(lats, 50)) if lats.size else 0.0
        ev["latency_p95_ms"] = float(np.percentile(lats, 95)) if lats.size else 0.0
        method_metrics[method] = ev

    # Paired significance comparisons on nDCG@K and Recall@K
    comparisons = [
        ("bm25", "hybrid"),
        ("bm25", "hybrid_rerank"),
        ("dense", "hybrid_rerank"),
        ("hybrid", "hybrid_rerank"),
    ]
    significance: dict[str, dict] = {}
    for base, cand in comparisons:
        significance[f"{cand}_vs_{base}_ndcg@{k}"] = paired_significance_test(
            per_query_store[base]["ndcg"],
            per_query_store[cand]["ndcg"],
        )
        significance[f"{cand}_vs_{base}_recall@{k}"] = paired_significance_test(
            per_query_store[base]["recall"],
            per_query_store[cand]["recall"],
        )

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit_sha(),
        "dataset": dataset.name,
        "mode": "lightweight" if lightweight else "full",
        "num_docs": len(dataset.corpus),
        "num_queries": len(dataset.queries),
        "k": k,
        "candidate_k": candidate_k,
        "embedding_model": emb_name,
        "reranker_model": rerank_name,
        "methods": method_metrics,
        "significance": significance,
    }

    markdown = format_markdown_report(report)
    return report, markdown


def format_markdown_report(report: dict) -> str:
    """Render ablation metrics and paired significance tests as a Markdown report."""
    k = report["k"]
    lines = [
        f"# CogInfera Retrieval Ablation Report (`{report['dataset']}`)",
        "",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **Git Commit:** `{report['git_commit']}`",
        f"- **Mode:** `{report['mode']}` | **Docs:** {report['num_docs']} | **Queries:** {report['num_queries']}",
        f"- **Embedding:** `{report['embedding_model']}` | **Reranker:** `{report['reranker_model']}`",
        "",
        "## Retrieval Results",
        "",
        f"| Method | Recall@{k} (95% CI) | nDCG@{k} (95% CI) | MRR@{k} | p50 (ms) | p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for method in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        m = report["methods"][method]
        r_ci = m[f"recall@{k}_ci95"]
        n_ci = m[f"ndcg@{k}_ci95"]
        lines.append(
            f"| `{method}` | "
            f"{m[f'recall@{k}']:.4f} ({r_ci[0]:.3f}–{r_ci[1]:.3f}) | "
            f"{m[f'ndcg@{k}']:.4f} ({n_ci[0]:.3f}–{n_ci[1]:.3f}) | "
            f"{m[f'mrr@{k}']:.4f} | "
            f"{m['latency_p50_ms']:.2f} | {m['latency_p95_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Paired Statistical Significance Tests",
            "",
            "| Comparison | Mean Diff | Paired t-test p | Wilcoxon p | Sig (p < 0.05) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )

    for comp, sig in report["significance"].items():
        lines.append(
            f"| `{comp}` | {sig['mean_diff']:+.4f} | {sig['t_pvalue']:.4f} | "
            f"{sig['wilcoxon_pvalue']:.4f} | {'Yes' if sig['significant_05'] else 'No'} |"
        )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CogInfera RAG Retrieval Ablation")
    parser.add_argument("--dataset", default="smoke", help="Dataset: smoke, scifact, nfcorpus, fiqa, arguana")
    parser.add_argument("--k", type=int, default=10, help="Cutoff K for Recall@K and nDCG@K")
    parser.add_argument("--candidate-k", type=int, default=20, help="Initial candidate depth per retriever")
    parser.add_argument("--max-queries", type=int, default=None, help="Limit number of queries")
    parser.add_argument("--max-corpus", type=int, default=None, help="Limit corpus size (keeps all relevant docs)")
    parser.add_argument("--lightweight", action="store_true", help="Use fast deterministic embedder/reranker (CI mode)")
    parser.add_argument("--log-mlflow", action="store_true", help="Log run metrics and artifacts to MLflow")
    parser.add_argument(
        "--min-recall-at-10",
        type=float,
        default=None,
        help="Optional regression gate: fail with exit code 1 if hybrid_rerank Recall@K is below threshold",
    )
    args = parser.parse_args(argv)

    dataset = load_beir_dataset(
        dataset_name=args.dataset,
        max_queries=args.max_queries,
        max_corpus=args.max_corpus,
    )
    report, markdown = run_ablation(
        dataset=dataset,
        k=args.k,
        candidate_k=args.candidate_k,
        lightweight=args.lightweight,
    )

    artifact_paths = save_eval_history(report, markdown)
    print(markdown)
    print(f"[Saved] Latest report -> {artifact_paths['latest_path']}")

    if args.log_mlflow:
        run_id = log_ablation_to_mlflow(report, artifact_paths=artifact_paths)
        print(f"[MLflow] Logged run_id={run_id}")

    if args.min_recall_at_10 is not None:
        actual = report["methods"]["hybrid_rerank"][f"recall@{args.k}"]
        if actual < args.min_recall_at_10:
            print(
                f"[GATE FAILED] hybrid_rerank Recall@{args.k}={actual:.4f} < {args.min_recall_at_10:.4f}",
                file=sys.stderr,
            )
            return 1
        print(f"[GATE PASSED] hybrid_rerank Recall@{args.k}={actual:.4f} >= {args.min_recall_at_10:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
