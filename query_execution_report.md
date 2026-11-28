# CogInfera v2 — Query Execution Report

**Query Evaluated:** `"whats a deadlock and how to prevent it"`
**Source Material:** *Operating Systems: Three Easy Pieces* (560 indexed chunks in `data/faiss.index` + `data/chunks.json`)
**Base LLM:** `gemini-4-hydrogen` (via `google-genai` SDK, native JSON mode enabled)
**Embedding / Reranker:** `BAAI/bge-small-en` (384d) + `cross-encoder/ms-marco-MiniLM-L-6-v2`
**Total End-to-End Runtime:** `121.18s` (including Self-RAG refinement pass)

This report is a live execution trace from CogInfera v2 (`api/orchestrator_adapter.py`) showing every stage, measured latency, and how Self-RAG caught missing context and wording extrapolation instead of hallucinating.

---

## Stage Latency Breakdown

| Stage | Component | Measured Time | Output Summary |
| :--- | :--- | :---: | :--- |
| 1. Planning | `QueryPlanner` | `4.36s` | `multi_hop` → 2 atomic sub-queries |
| 2. Retrieval | `RetrievalController` + `HybridRetriever` | `40.86s` | 16 deduplicated chunks (FAISS + BM25 + RRF + Cross-Encoder) |
| 3. Compression | `ContextCompressor` | `13.43s` | Grounded extractive summary with page citations |
| 4. Graph Reasoning | `GraphReasoner` | `13.44s` | NetworkX entity graph + 5 multi-hop paths |
| 5. Multi-Pass Reasoning | `MultiPassReasoner` | `27.56s` | Fact extraction → relationship mapping → draft answer |
| 6. Self-RAG Validation + Retry | `SelfRAGValidator` + Refinement | `21.53s` | `is_grounded=true`, `is_complete=false`, `needs_retry=true` → refined answer |
| **Total** | **End-to-End Pipeline** | **`121.18s`** | Grounded final answer with explicit missing-context notice |

---

## 1. Query Planning & Decomposition (`agents/query_planner.py`)

- **Duration:** `4.36s`
- **LLM Output (native JSON mode):**
  ```json
  {
    "complexity": "multi_hop",
    "sub_queries": [
      "What is a deadlock?",
      "How to prevent a deadlock?"
    ],
    "reasoning": "The question asks for two distinct pieces of information: the definition of a deadlock and strategies for preventing it."
  }
  ```

---

## 2. Agentic Hybrid Retrieval (`agents/retrieval_controller.py`, `retrieval/hybrid.py`)

- **Duration:** `40.86s`
- **Pipeline:** For each sub-query, ran `DenseSearch` (FAISS `IndexFlatIP`, top-20) + `SparseSearch` (BM25Okapi, top-20) → merged via Reciprocal Rank Fusion (`k=60`) → reranked with `cross-encoder/ms-marco-MiniLM-L-6-v2` (top-10).
- **Deduplicated Output:** **16 chunks**, primarily from *COMMON CONCURRENCY PROBLEMS* (pages 396–407, including page 401 *Conditions for Deadlock*, page 403 *Wait-Free / Releasing Resources*, and page 407 *References*).

---

## 3. Context Compression (`reasoning/context_compressor.py`)

- **Duration:** `13.43s`
- **Output:** Condensed the retrieved chunks into grounded bullets preserving exact page citations (pp. 403, 407) covering Dijkstra's *deadly embrace* (1964), Coffman et al. (1971), Jula et al.'s *Deadlock Immunity* (2008), releasing held locks/memory on retry (p. 403), and Herlihy's wait-free synchronization via `CompareAndSwap` (pp. 403, 407).
- **Diagnostic insight:** Notice that `Conditions for Deadlock` (p. 401) was retrieved at rank 6 (score `-0.2438`) but dropped during compression—directly surfacing a real retrieval/compression improvement opportunity that Self-RAG then flagged in Stage 6.

---

## 4. Dynamic Graph Reasoning (`reasoning/graph_reasoner.py`)

- **Duration:** `13.44s`
- **Extracted Multi-Hop Paths (`NetworkX`):**
  - `Jula et al. --[explored]--> Deadlock Immunity`
  - `Releasing Held Resources and Retrying --[releases acquired locks when failing to acquire another lock before retrying]--> Locks`
  - `Wait-Free Synchronization --[eliminates the need for]--> Mutual Exclusion`
  - `Wait-Free Synchronization --[uses atomic hardware instructions like]--> CompareAndSwap`
  - `Wait-Free Synchronization --[replaces explicit locks and is often more difficult than correctly using]--> Locks`

---

## 5. Multi-Pass Reasoning (`reasoning/multi_pass.py`)

- **Duration:** `27.56s`
- **3 Passes:**
  1. **Fact Extraction:** Extracted 10 atomic, page-cited facts strictly from compressed context.
  2. **Relationship Mapping:** Mapped chronological lineage (Dijkstra → Coffman → Herlihy → Jula), causal chains (`CompareAndSwap → No Locks → No Deadlock`, livelock trade-off), and structural gaps.
  3. **Draft Synthesis:** Produced a structured answer explicitly marking missing items rather than hallucinating from parametric memory.

---

## 6. Self-RAG Validation & Refinement (`reasoning/self_rag.py`)

- **Duration:** `21.53s` (validation + refinement pass)
- **Validation JSON:**
  ```json
  {
    "is_complete": false,
    "is_grounded": true,
    "confidence": 0.9,
    "issues": [
      "The answer cannot provide a definition of what a deadlock is because the retrieved context lacks one.",
      "Only two prevention techniques (and one related defense) are covered; earlier deadlock prevention techniques (such as addressing the Coffman conditions like circular wait or hold-and-wait) are missing from the context.",
      "Minor wording extrapolation: the answer states releasing held resources is 'only practical' in limited circumstances whereas the context states it 'works well' in limited circumstances, and explicitly attributes livelock to the retry-loop mechanism as a 'trade-off'."
    ],
    "needs_retry": true
  }
  ```
- **Refinement Action:** Triggered the automatic refinement pass, tightening phrasing back to the exact source wording (*"works well in limited circumstances"*) and adding a clear **Missing Information Notice** pointing to the exact pages needed.

---

## Final Output (Saved to `output_answer.txt`)

See [output_answer.txt](output_answer.txt) for the full CLI output generated by this run.
