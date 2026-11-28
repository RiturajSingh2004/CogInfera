"""
CogInfera v2 — MLflow Versioning & Evaluation History Tracker (Project 14)

Logs retrieval ablation runs (params, recall@10, nDCG@10, latency, p-values,
and markdown/JSON artifacts) to MLflow, appends to local JSONL history, and
optionally syncs evaluation artifacts to Google Cloud Storage when GCP_ENABLED=true.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime

import config


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.ROOT_DIR,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def save_eval_history(report: dict, markdown_report: str) -> dict[str, str]:
    """Persist latest_eval.json, markdown report, and append to history.jsonl."""
    os.makedirs(config.EVAL_RESULTS_DIR, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dataset = report.get("dataset", "unknown")

    json_path = os.path.join(config.EVAL_RESULTS_DIR, f"ablation_{dataset}_{ts}.json")
    md_path = os.path.join(config.EVAL_RESULTS_DIR, f"ablation_{dataset}_{ts}.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown_report)
    with open(config.EVAL_LATEST_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    k = report.get("k", 10)
    history_entry = {
        "timestamp_utc": report.get("timestamp_utc"),
        "git_commit": report.get("git_commit"),
        "dataset": dataset,
        "k": k,
        "methods": {
            method: {
                f"recall@{k}": metrics.get(f"recall@{k}"),
                f"ndcg@{k}": metrics.get(f"ndcg@{k}"),
                "latency_p50_ms": metrics.get("latency_p50_ms"),
                "latency_p95_ms": metrics.get("latency_p95_ms"),
            }
            for method, metrics in report.get("methods", {}).items()
        },
    }
    with open(config.EVAL_HISTORY_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(history_entry) + "\n")

    paths = {
        "json_path": json_path,
        "md_path": md_path,
        "latest_path": config.EVAL_LATEST_PATH,
        "history_path": config.EVAL_HISTORY_PATH,
    }

    # Optional GCP Cloud Storage sync
    if config.GCP_ENABLED:
        try:
            from gcp.storage import GCSStorage

            gcs = GCSStorage()
            gcs.upload_eval_artifacts(paths)
        except Exception as exc:
            print(f"[MLflow/GCS] Optional GCS sync skipped due to error: {exc}")

    return paths


def log_ablation_to_mlflow(
    report: dict,
    artifact_paths: dict[str, str] | None = None,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
) -> str | None:
    """Log retrieval ablation metrics, params, and artifacts to MLflow."""
    import mlflow

    uri = tracking_uri or config.MLFLOW_TRACKING_URI
    exp_name = experiment_name or config.MLFLOW_EXPERIMENT_NAME
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(exp_name)

    k = report.get("k", 10)
    run_name = f"{report.get('dataset', 'eval')}_{report.get('mode', 'full')}_{_git_commit_sha()}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "dataset": report.get("dataset"),
                "mode": report.get("mode"),
                "num_docs": report.get("num_docs"),
                "num_queries": report.get("num_queries"),
                "k": k,
                "embedding_model": report.get("embedding_model"),
                "reranker_model": report.get("reranker_model"),
                "rrf_k": config.RRF_K,
                "dense_top_k": config.DENSE_TOP_K,
                "sparse_top_k": config.SPARSE_TOP_K,
                "git_commit": report.get("git_commit", _git_commit_sha()),
            }
        )

        flat_metrics: dict[str, float] = {}
        for method, m in report.get("methods", {}).items():
            flat_metrics[f"{method}_recall_at_{k}"] = float(m[f"recall@{k}"])
            flat_metrics[f"{method}_ndcg_at_{k}"] = float(m[f"ndcg@{k}"])
            flat_metrics[f"{method}_mrr_at_{k}"] = float(m[f"mrr@{k}"])
            flat_metrics[f"{method}_latency_p50_ms"] = float(m["latency_p50_ms"])
            flat_metrics[f"{method}_latency_p95_ms"] = float(m["latency_p95_ms"])

        for comp_name, sig in report.get("significance", {}).items():
            safe_name = comp_name.replace(" ", "_").replace(">", "vs").replace("@", "_at_")
            flat_metrics[f"sig_{safe_name}_diff"] = float(sig["mean_diff"])
            flat_metrics[f"sig_{safe_name}_tpval"] = float(sig["t_pvalue"])

        mlflow.log_metrics(flat_metrics)

        if artifact_paths:
            for key in ("json_path", "md_path"):
                path = artifact_paths.get(key)
                if path and os.path.isfile(path):
                    mlflow.log_artifact(path, artifact_path="ablation_reports")

        return run.info.run_id
