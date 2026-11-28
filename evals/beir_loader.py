"""
CogInfera v2 — BEIR Subset Loader + Built-in Smoke Benchmark

Downloads and parses official BEIR datasets (e.g. scifact, nfcorpus, fiqa)
without requiring the heavy `beir` package, and includes a fast offline
`smoke` dataset for CI and unit testing.
"""

from __future__ import annotations

import csv
import json
import os
import urllib.request
import zipfile
from dataclasses import dataclass

import config

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
SUPPORTED_BEIR_DATASETS = {"scifact", "nfcorpus", "fiqa", "arguana", "scidocs"}


@dataclass
class RetrievalDataset:
    name: str
    corpus: dict[str, dict[str, str]]          # doc_id -> {"title": ..., "text": ...}
    queries: dict[str, str]                    # query_id -> query_text
    qrels: dict[str, dict[str, float]]         # query_id -> {doc_id: relevance}


def load_smoke_dataset() -> RetrievalDataset:
    """Small offline AI-Systems & RAG benchmark for fast CI and regression checks."""
    corpus = {
        "d01": {
            "title": "PagedAttention and KV Cache Memory",
            "text": "PagedAttention divides the key-value cache of each request into non-contiguous fixed-size memory blocks, eliminating external fragmentation in vLLM serving.",
        },
        "d02": {
            "title": "Continuous Batching in Orca",
            "text": "Iteration-level scheduling, also called continuous batching, inserts new requests and evicts finished sequences after every decode token step to maximize GPU throughput.",
        },
        "d03": {
            "title": "RadixAttention Prefix Caching",
            "text": "SGLang stores KV cache prefixes in a radix tree so requests sharing system prompts or few-shot examples reuse cached prefill states with minimal TTFT.",
        },
        "d04": {
            "title": "Reciprocal Rank Fusion for Hybrid Search",
            "text": "Reciprocal Rank Fusion combines sparse BM25 lexical rankings and dense FAISS vector rankings using 1/(k + rank), improving recall without score calibration.",
        },
        "d05": {
            "title": "Cross-Encoder Reranking",
            "text": "A cross-encoder jointly attends over query and passage tokens, yielding higher nDCG@10 precision than bi-encoder dot products at the cost of extra latency.",
        },
        "d06": {
            "title": "Raft Consensus Leader Election",
            "text": "Raft achieves linearizable state machine replication via randomized election timeouts, term numbers, and majority quorum log replication across cluster nodes.",
        },
        "d07": {
            "title": "PostgreSQL Connection Pooling",
            "text": "PgBouncer in transaction pooling mode multiplexes thousands of FastAPI client connections onto a bounded pool of Postgres backend processes to prevent pool exhaustion.",
        },
        "d08": {
            "title": "Redis Cache Stampede Mitigation",
            "text": "Single-flight request coalescing, probabilistic early expiration, and jittered TTLs prevent thundering-herd cache stampedes when a hot Redis key expires.",
        },
        "d09": {
            "title": "Open-Loop vs Closed-Loop Load Testing",
            "text": "Closed-loop load generators throttle request arrivals during server stalls, hiding tail latency via coordinated omission, whereas open-loop benchmarks preserve true p99 latency.",
        },
        "d10": {
            "title": "FlashAttention IO-Aware Tiling",
            "text": "FlashAttention tiles Q, K, V blocks into fast GPU SRAM and computes online softmax to avoid materializing the quadratic attention matrix in HBM.",
        },
        "d11": {
            "title": "Prefill vs Decode Arithmetic Intensity",
            "text": "LLM prefill processes prompt tokens in parallel and is compute-bound, while autoregressive decode generates one token per step and is HBM memory-bandwidth-bound.",
        },
        "d12": {
            "title": "Speculative Decoding Verification",
            "text": "A small draft model proposes candidate tokens that a larger target model verifies in parallel in one forward pass, accelerating low-batch decode without changing the output distribution.",
        },
        "d13": {
            "title": "Kubernetes HPA on Queue Depth",
            "text": "Autoscaling vLLM pods on pending request queue depth or KV-cache utilization responds faster to traffic spikes than CPU utilization metrics.",
        },
        "d14": {
            "title": "MLflow Experiment Versioning",
            "text": "MLflow logs retrieval parameters, recall@10, nDCG@10, and artifact tables across scheduled CI runs to detect silent quality regressions over time.",
        },
        "d15": {
            "title": "GCP Cloud Run Serverless Containers",
            "text": "Google Cloud Run deploys containerized FastAPI services with automatic HTTPS, request-based scaling to zero, and Secret Manager integration for API keys.",
        },
        "d16": {
            "title": "Google Cloud Storage Artifact Sync",
            "text": "Persisting FAISS indexes, chunk metadata, and evaluation reports in Google Cloud Storage keeps stateless Cloud Run containers reproducible across restarts.",
        },
        "d17": {
            "title": "Paired Significance Testing in IR",
            "text": "Paired t-tests and Wilcoxon signed-rank tests over per-query nDCG@10 scores separate genuine retrieval improvements from random sampling noise.",
        },
        "d18": {
            "title": "FSDP and ZeRO-3 Sharded Training",
            "text": "Fully Sharded Data Parallel partitions model weights, gradients, and optimizer states across GPUs, overlapping all-gather and reduce-scatter communication with compute.",
        },
        "d19": {
            "title": "Tokenization Fertility Across Languages",
            "text": "Subword tokenizers trained primarily on English exhibit higher tokens-per-word fertility on Hindi, Tamil, and Arabic, increasing API latency and cost.",
        },
        "d20": {
            "title": "Server-Sent Events for LLM Streaming",
            "text": "SSE streams incremental tokens over HTTP with keepalive comments and X-Accel-Buffering disabled so reverse proxies flush chunks immediately.",
        },
    }

    queries = {
        "q01": "How does vLLM eliminate KV cache fragmentation?",
        "q02": "How does continuous batching improve GPU serving throughput?",
        "q03": "How to reuse shared system prompt prefixes to reduce TTFT?",
        "q04": "How does Reciprocal Rank Fusion merge BM25 and dense FAISS search?",
        "q05": "Why do cross-encoder rerankers improve nDCG@10 over bi-encoders?",
        "q06": "Why does closed-loop load testing hide p99 tail latency?",
        "q07": "Why is LLM decode memory-bandwidth bound while prefill is compute bound?",
        "q08": "How do you prevent Postgres connection pool exhaustion and Redis cache stampede?",
        "q09": "How to track recall@10 regressions across scheduled evaluation runs with MLflow?",
        "q10": "How do you deploy a stateless FastAPI RAG service on GCP Cloud Run with persistent indexes?",
    }

    qrels = {
        "q01": {"d01": 2.0, "d03": 1.0},
        "q02": {"d02": 2.0, "d11": 1.0},
        "q03": {"d03": 2.0, "d01": 1.0},
        "q04": {"d04": 2.0, "d05": 1.0},
        "q05": {"d05": 2.0, "d04": 1.0},
        "q06": {"d09": 2.0},
        "q07": {"d11": 2.0, "d10": 1.0},
        "q08": {"d07": 2.0, "d08": 2.0},
        "q09": {"d14": 2.0, "d17": 1.0},
        "q10": {"d15": 2.0, "d16": 2.0},
    }

    return RetrievalDataset(name="smoke", corpus=corpus, queries=queries, qrels=qrels)


def load_beir_dataset(
    dataset_name: str = "scifact",
    data_dir: str | None = None,
    split: str = "test",
    max_queries: int | None = None,
    max_corpus: int | None = None,
) -> RetrievalDataset:
    """Load a BEIR dataset (or the built-in `smoke` dataset).

    If `max_corpus` is set, guarantees all relevant documents from the selected
    qrels are included, then fills remaining slots with distractors.
    """
    name = dataset_name.strip().lower()
    if name == "smoke":
        ds = load_smoke_dataset()
        if max_queries:
            qids = sorted(ds.queries.keys())[:max_queries]
            ds.queries = {q: ds.queries[q] for q in qids}
            ds.qrels = {q: ds.qrels[q] for q in qids if q in ds.qrels}
        return ds

    if name not in SUPPORTED_BEIR_DATASETS:
        raise ValueError(
            f"Unsupported dataset '{name}'. Choose 'smoke' or one of {sorted(SUPPORTED_BEIR_DATASETS)}."
        )

    base_dir = data_dir or os.path.join(config.ROOT_DIR, "evals", "datasets")
    os.makedirs(base_dir, exist_ok=True)
    dataset_dir = os.path.join(base_dir, name)

    if not os.path.isdir(dataset_dir):
        zip_path = os.path.join(base_dir, f"{name}.zip")
        url = f"{BEIR_BASE_URL}/{name}.zip"
        print(f"[BEIR] Downloading {url} ...")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(base_dir)
        os.remove(zip_path)

    # 1. Load qrels
    qrels_path = os.path.join(dataset_dir, "qrels", f"{split}.tsv")
    qrels: dict[str, dict[str, float]] = {}
    with open(qrels_path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = row["query-id"]
            did = row["corpus-id"]
            score = float(row["score"])
            if score > 0:
                qrels.setdefault(qid, {})[did] = score

    # 2. Load queries (filtered to those with qrels)
    queries_path = os.path.join(dataset_dir, "queries.jsonl")
    queries: dict[str, str] = {}
    with open(queries_path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            qid = str(obj["_id"])
            if qid in qrels:
                queries[qid] = obj["text"]

    if max_queries is not None and len(queries) > max_queries:
        selected_qids = sorted(queries.keys())[:max_queries]
        queries = {q: queries[q] for q in selected_qids}
        qrels = {q: qrels[q] for q in selected_qids}

    needed_doc_ids = {did for rels in qrels.values() for did in rels}

    # 3. Load corpus
    corpus_path = os.path.join(dataset_dir, "corpus.jsonl")
    corpus: dict[str, dict[str, str]] = {}
    distractors: list[tuple[str, dict[str, str]]] = []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            did = str(obj["_id"])
            entry = {"title": obj.get("title", ""), "text": obj.get("text", "")}
            if max_corpus is None or did in needed_doc_ids:
                corpus[did] = entry
            elif len(distractors) < max_corpus:
                distractors.append((did, entry))

    if max_corpus is not None:
        for did, entry in distractors:
            if len(corpus) >= max_corpus:
                break
            corpus[did] = entry

    return RetrievalDataset(name=name, corpus=corpus, queries=queries, qrels=qrels)
