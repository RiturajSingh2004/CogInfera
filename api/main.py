"""
CogInfera v2 — Production FastAPI Backend

Endpoints:
  GET  /health          → lightweight liveness probe (Cloud Run / K8s)
  GET  /ready           → readiness probe with provider & index status
  GET  /status          → indexing & provider status
  GET  /metrics         → Prometheus metrics (latency, request counts, latest recall@10)
  GET  /eval/latest     → latest tracked retrieval ablation metrics
  POST /ingest          → upload + ingest PDF (+ optional GCS sync)
  POST /query/stream    → SSE stream of pipeline stages
"""

import json
import os
import sys
import tempfile
import time
from typing import TYPE_CHECKING

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

if TYPE_CHECKING:
    from api.orchestrator_adapter import OrchestratorAdapter

app = FastAPI(title="CogInfera API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Prometheus Metrics ──────────────────────────────────────────────
HTTP_REQUESTS_TOTAL = Counter(
    "coginfera_http_requests_total",
    "Total HTTP requests handled by CogInfera API",
    ["method", "path", "status"],
)
HTTP_REQUEST_LATENCY = Histogram(
    "coginfera_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
)
RETRIEVAL_RECALL_AT_10 = Gauge(
    "coginfera_retrieval_recall_at_10",
    "Latest tracked hybrid_rerank Recall@10 from scheduled evaluation",
)
RETRIEVAL_NDCG_AT_10 = Gauge(
    "coginfera_retrieval_ndcg_at_10",
    "Latest tracked hybrid_rerank nDCG@10 from scheduled evaluation",
)


@app.middleware("http")
async def record_metrics(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    HTTP_REQUESTS_TOTAL.labels(
        method=request.method,
        path=request.url.path,
        status=str(response.status_code),
    ).inc()
    HTTP_REQUEST_LATENCY.labels(method=request.method, path=request.url.path).observe(elapsed)
    return response


# Singleton adapter (loads models lazily on first pipeline call)
_adapter: "OrchestratorAdapter | None" = None


def get_adapter() -> "OrchestratorAdapter":
    global _adapter
    if _adapter is None:
        from api.orchestrator_adapter import OrchestratorAdapter

        _adapter = OrchestratorAdapter()
    return _adapter


def _load_latest_eval() -> dict | None:
    if not os.path.isfile(config.EVAL_LATEST_PATH):
        return None
    try:
        with open(config.EVAL_LATEST_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ── Models ──────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str


# ── Health, Observability & Eval Routes ─────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": app.version,
        "llm_provider": config.LLM_PROVIDER,
        "llm_model": config.GEMINI_MODEL if config.LLM_PROVIDER == "gemini" else config.LLM_MODEL,
        "gcp_enabled": config.GCP_ENABLED,
    }


@app.get("/ready")
def ready():
    index_present = os.path.isfile(config.FAISS_INDEX_PATH) and os.path.isfile(config.CHUNKS_PATH)
    return {
        "ready": True,
        "index_present_on_disk": index_present,
        "adapter_initialized": _adapter is not None,
        "gcp_enabled": config.GCP_ENABLED,
        "gcp_project_id": config.GCP_PROJECT_ID if config.GCP_ENABLED else None,
    }


@app.get("/eval/latest")
def eval_latest():
    report = _load_latest_eval()
    if report is None:
        raise HTTPException(
            404,
            "No evaluation report found yet. Run `python -m evals.retrieval_ablation --dataset smoke --lightweight`.",
        )
    return report


@app.get("/metrics")
def metrics():
    report = _load_latest_eval()
    if report and "methods" in report and "hybrid_rerank" in report["methods"]:
        k = report.get("k", 10)
        hr = report["methods"]["hybrid_rerank"]
        if f"recall@{k}" in hr:
            RETRIEVAL_RECALL_AT_10.set(float(hr[f"recall@{k}"]))
        if f"ndcg@{k}" in hr:
            RETRIEVAL_NDCG_AT_10.set(float(hr[f"ndcg@{k}"]))
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ── Core RAG Routes ─────────────────────────────────────────────────
@app.get("/status")
def status():
    return get_adapter().status()


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", mode="wb") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    try:
        result = get_adapter().ingest(tmp_path)
    except Exception as e:
        raise HTTPException(500, str(e)) from e
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    return result


@app.post("/query/stream")
async def query_stream(req: QueryRequest):
    """Server-Sent Events stream of pipeline stage results.

    Runs the synchronous pipeline in a background thread and
    sends SSE keepalive pings every second so the client connection
    never times out between slow LLM calls.
    """
    import asyncio
    import queue
    import threading

    result_queue: queue.Queue = queue.Queue()
    _SENTINEL = object()

    def run_pipeline():
        try:
            for stage_dict in get_adapter().query_stream(req.question):
                result_queue.put(stage_dict)
        except Exception as e:
            result_queue.put({"stage": "error", "data": {"message": str(e)}})
        finally:
            result_queue.put(_SENTINEL)

    thread = threading.Thread(target=run_pipeline, daemon=True)
    thread.start()

    async def event_generator():
        loop = asyncio.get_event_loop()
        while True:
            try:
                item = await loop.run_in_executor(None, result_queue.get, True, 1.0)
                if item is _SENTINEL:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            except queue.Empty:
                yield ": keepalive\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("api.main:app", host="0.0.0.0", port=port)
