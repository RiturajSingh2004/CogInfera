# CogInfera v2

![Python](https://img.shields.io/badge/python-3.10+-blue.svg) ![RAG](https://img.shields.io/badge/Architecture-Production%20RAG-brightgreen) ![LLM](https://img.shields.io/badge/LLM-Gemini%20(hydrogen)%20%7C%20OpenRouter-orange) ![MLOps](https://img.shields.io/badge/MLOps-MLflow%20%7C%20GitHub%20Actions-blueviolet) ![GCP](https://img.shields.io/badge/Cloud-Optional%20GCP%20Cloud%20Run%20%2B%20GCS-4285F4)

**Agentic + Hierarchical + Graph-Augmented + Self-Reflective RAG Engine — Productionized with Retrieval Ablation, MLflow Versioning, Scheduled Evals, and Optional GCP Integration**

![System Architecture](system_architecture_diagram.png)

## What's New in v2

Upgraded according to **Project 12 (RAG Retrieval Ablation)** and **Project 14 (Production-ize CogInfera)**:

1. **Multi-Provider LLM Client (`llm_client.py`):**
   - Defaults to **Gemini API (`gemini-4-hydrogen` model)** via the official `google-genai` SDK (`GEMINI_API_KEY` in `.env`).
   - Optional **Vertex AI** mode (`GCP_ENABLED=true`, `GCP_USE_VERTEX_AI=true`).
   - Retains **OpenRouter** as a switchable fallback (`LLM_PROVIDER=openrouter`).
2. **RAG Retrieval Ablation Benchmark (`evals/`):**
   - Compares **BM25**, **Dense (FAISS)**, **Hybrid (RRF)**, and **Hybrid + Cross-Encoder Reranking** on **BEIR** subsets (`scifact`, `nfcorpus`, `fiqa`, `arguana`) or the fast offline `smoke` benchmark.
   - Computes **Recall@10**, **nDCG@10**, **MRR@10**, **p50/p95 latency**, **95% bootstrap CIs**, and **paired significance tests** (paired t-test & Wilcoxon signed-rank).
3. **Production MLOps & Observability:**
   - **MLflow tracking** (`evals/mlflow_tracker.py`) logging params, metrics, p-values, and Markdown/JSON reports over time.
   - **GitHub Actions CI/CD** (`.github/workflows/ci.yml` for lint, unit tests, and Recall@10 regression gate; `.github/workflows/scheduled-eval.yml` for weekly scheduled evaluation).
   - **FastAPI v2** (`/health`, `/ready`, `/metrics` Prometheus endpoint, `/eval/latest`, `/status`, `/ingest`, `/query/stream`) + `Dockerfile` + `docker-compose.yml` (API + Streamlit + MLflow UI).
4. **Optional GCP Integration (`gcp/`):**
   - Controlled cleanly via `GCP_ENABLED=true/false` (100% local when `false`).
   - Pre-configured for account `devstar3913@gcplab.me` and project `geminisprints26blr-3913`:
     - **GCS sync** (`gcp/storage.py`) for FAISS index, `chunks.json`, `hierarchy.json`, and evaluation reports.
     - **Secret Manager** (`gcp/secret_manager.py`) for `GEMINI_API_KEY`.
     - **Cloud Run + Cloud Run Jobs** deployment scripts (`gcp/deploy_cloud_run.ps1`, `gcp/deploy_cloud_run.sh`).

## Project Structure

```text
CogInfera/
├── .github/workflows/ # CI/CD (ci.yml) + Scheduled Recall@10 eval (scheduled-eval.yml)
├── agents/            # Query planning & retrieval orchestration
├── api/               # FastAPI v2 server (/health, /ready, /metrics, /eval/latest, /query/stream)
├── data/              # Local storage for FAISS index and chunk metadata
├── evals/             # BEIR loader, Recall@10/nDCG@10 + significance tests, MLflow tracker
├── gcp/               # Optional GCS sync, Secret Manager helper, Cloud Run deploy scripts
├── ingestion/         # PDF parsing, hierarchical chunking & embedding
├── reasoning/         # Multi-pass reasoning, graph logic, and Self-RAG
├── retrieval/         # Dense, sparse, & hybrid search implementations + reranking
├── tests/             # Pytest suite (metrics, ablation, LLM client, API, GCS sync)
├── ui/                # Streamlit frontend
├── config.py          # Centralized env-driven configuration
├── llm_client.py      # Unified Gemini (hydrogen) / Vertex AI / OpenRouter client
├── Dockerfile         # Cloud Run & Docker container image
└── docker-compose.yml # Local API + UI + MLflow stack
```

## Quick Start

1. **Configure `.env`:**
   ```bash
   cp .env.example .env
   # Add your GEMINI_API_KEY in .env (GEMINI_MODEL defaults to `hydrogen`)
   ```

2. **Install dependencies:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Run the Retrieval Ablation Benchmark (Project 12 & 14):**
   ```bash
   # Fast offline smoke run + MLflow logging + Recall@10 gate
   python -m evals.retrieval_ablation --dataset smoke --lightweight --log-mlflow --min-recall-at-10 0.70

   # Full BEIR SciFact ablation (BM25 vs Dense vs Hybrid vs Hybrid+Rerank)
   python -m evals.retrieval_ablation --dataset scifact --max-queries 100 --log-mlflow
   ```

4. **Run the API & UI locally:**
   ```bash
   python run.py
   # Or via Docker Compose (includes MLflow UI on :5000):
   docker compose up --build
   ```

5. **Run Tests:**
   ```bash
   pytest -v
   ```

## Optional GCP Deployment (`geminisprints26blr-3913`)

When ready to deploy to Cloud Run + GCS + Cloud Run scheduled evaluation job:

```powershell
# PowerShell (uses devstar3913@gcplab.me and geminisprints26blr-3913 by default)
.\gcp\deploy_cloud_run.ps1 -GeminiApiKey $env:GEMINI_API_KEY
```

## License

MIT License. See `LICENSE` for more information.
