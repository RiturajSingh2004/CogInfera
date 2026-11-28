"""
CogInfera v2 — Centralized Configuration

Supports:
  - Gemini API (default, hydrogen model) via `google-genai`
  - Vertex AI (optional GCP mode) via `google-genai`
  - OpenRouter (fallback / legacy provider) via `openai`
  - Optional GCP integration (GCS index/eval sync, Secret Manager, Cloud Run)
  - MLflow experiment tracking & scheduled retrieval evaluation
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


# ── LLM Provider ────────────────────────────────────────────────────
# Options: "gemini" (default) | "openrouter"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()

# Gemini API (add GEMINI_API_KEY in .env)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))

# OpenRouter (optional fallback)
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.5-9b")
LLM_REASONING_ENABLED = _env_bool("LLM_REASONING_ENABLED", True)

# ── Optional GCP Integration ────────────────────────────────────────
GCP_ENABLED = _env_bool("GCP_ENABLED", False)
GCP_USE_VERTEX_AI = _env_bool("GCP_USE_VERTEX_AI", False)
GCP_ACCOUNT = (os.getenv("GCP_ACCOUNT") or "").strip()
GCP_PROJECT_ID = (os.getenv("GCP_PROJECT_ID") or "").strip()
GCP_REGION = (os.getenv("GCP_REGION") or "us-central1").strip()
GCP_GCS_BUCKET = (
    os.getenv("GCP_GCS_BUCKET")
    or (f"coginfera-{GCP_PROJECT_ID}" if GCP_PROJECT_ID else "")
).strip()
GCP_GCS_PREFIX = (os.getenv("GCP_GCS_PREFIX") or "coginfera").strip()
GCP_SECRET_NAME = (os.getenv("GCP_SECRET_NAME") or "coginfera-gemini-api-key").strip()

# ── Embedding ───────────────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))

# ── Reranker ────────────────────────────────────────────────────────
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# ── Chunking ────────────────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))          # target tokens per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))     # overlap tokens between chunks

# ── Retrieval ───────────────────────────────────────────────────────
DENSE_TOP_K = int(os.getenv("DENSE_TOP_K", "20"))         # candidates from FAISS
SPARSE_TOP_K = int(os.getenv("SPARSE_TOP_K", "20"))       # candidates from BM25
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "10"))       # final top-k after reranking
RRF_K = int(os.getenv("RRF_K", "60"))                     # RRF constant

# ── Agentic Controller ─────────────────────────────────────────────
MAX_RETRIEVAL_ITERATIONS = int(os.getenv("MAX_RETRIEVAL_ITERATIONS", "3"))

# ── MLflow & Evaluation ─────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{os.path.join(ROOT_DIR, 'mlflow.db').replace(os.sep, '/')}",
)
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "coginfera-retrieval-ablation")
EVAL_RESULTS_DIR = os.path.join(ROOT_DIR, "evals", "results")
EVAL_LATEST_PATH = os.path.join(EVAL_RESULTS_DIR, "latest_eval.json")
EVAL_HISTORY_PATH = os.path.join(EVAL_RESULTS_DIR, "history.jsonl")

# ── Paths ───────────────────────────────────────────────────────────
DATA_DIR = os.path.join(ROOT_DIR, "data")
FAISS_INDEX_PATH = os.path.join(DATA_DIR, "faiss.index")
HIERARCHY_PATH = os.path.join(DATA_DIR, "hierarchy.json")
CHUNKS_PATH = os.path.join(DATA_DIR, "chunks.json")
