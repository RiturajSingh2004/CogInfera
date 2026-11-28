# CogInfera Retrieval Ablation Report (`smoke`)

- **Timestamp (UTC):** 2026-11-28T14:32:47.204944+00:00
- **Git Commit:** `671bd42`
- **Mode:** `lightweight` | **Docs:** 20 | **Queries:** 10
- **Embedding:** `lightweight-hashing-256d` | **Reranker:** `lightweight-lexical-bigram`

## Retrieval Results

| Method | Recall@10 (95% CI) | nDCG@10 (95% CI) | MRR@10 | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.7500 (0.600–0.900) | 0.9019 (0.853–0.954) | 1.0000 | 0.14 | 0.90 |
| `dense` | 0.7500 (0.600–0.900) | 0.8689 (0.773–0.943) | 0.9500 | 0.06 | 0.95 |
| `hybrid` | 0.7500 (0.600–0.900) | 0.9040 (0.855–0.956) | 1.0000 | 0.21 | 1.86 |
| `hybrid_rerank` | 0.7500 (0.600–0.900) | 0.9019 (0.853–0.954) | 1.0000 | 0.51 | 2.18 |

## Paired Statistical Significance Tests

| Comparison | Mean Diff | Paired t-test p | Wilcoxon p | Sig (p < 0.05) |
| :--- | :---: | :---: | :---: | :---: |
| `hybrid_vs_bm25_ndcg@10` | +0.0021 | 0.3434 | 1.0000 | No |
| `hybrid_vs_bm25_recall@10` | +0.0000 | 1.0000 | 1.0000 | No |
| `hybrid_rerank_vs_bm25_ndcg@10` | +0.0000 | 1.0000 | 1.0000 | No |
| `hybrid_rerank_vs_bm25_recall@10` | +0.0000 | 1.0000 | 1.0000 | No |
| `hybrid_rerank_vs_dense_ndcg@10` | +0.0330 | 0.3035 | 0.2500 | No |
| `hybrid_rerank_vs_dense_recall@10` | +0.0000 | 1.0000 | 1.0000 | No |
| `hybrid_rerank_vs_hybrid_ndcg@10` | -0.0021 | 0.3434 | 1.0000 | No |
| `hybrid_rerank_vs_hybrid_recall@10` | +0.0000 | 1.0000 | 1.0000 | No |
