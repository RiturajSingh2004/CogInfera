#!/usr/bin/env bash
# Optional GCP Cloud Run + Cloud Scheduler deployment for CogInfera v2.
# Reads GCP_PROJECT_ID (required) and GCP_ACCOUNT (optional) from environment.
set -euo pipefail

ACCOUNT="${GCP_ACCOUNT:-}"
PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID in your environment before running deploy_cloud_run.sh}"
REGION="${GCP_REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-coginfera-api}"
EVAL_JOB_NAME="${EVAL_JOB_NAME:-coginfera-scheduled-eval}"
BUCKET_NAME="${GCP_GCS_BUCKET:-coginfera-${PROJECT_ID}}"
GEMINI_MODEL="${GEMINI_MODEL:-gemini-4-hydrogen}"

if [[ -n "${ACCOUNT}" ]]; then
  gcloud config set account "${ACCOUNT}"
fi
gcloud config set project "${PROJECT_ID}"

gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  storage.googleapis.com \
  secretmanager.googleapis.com \
  cloudscheduler.googleapis.com \
  aiplatform.googleapis.com

if ! gcloud storage buckets list "gs://${BUCKET_NAME}" --format="value(name)" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${BUCKET_NAME}" \
    --location="${REGION}" \
    --uniform-bucket-level-access
fi

if [[ -n "${GEMINI_API_KEY:-}" ]]; then
  if ! gcloud secrets describe coginfera-gemini-api-key >/dev/null 2>&1; then
    gcloud secrets create coginfera-gemini-api-key --replication-policy="automatic"
  fi
  printf "%s" "${GEMINI_API_KEY}" | gcloud secrets versions add coginfera-gemini-api-key --data-file=-
fi

IMAGE_URI="gcr.io/${PROJECT_ID}/${SERVICE_NAME}:latest"
gcloud builds submit --tag "${IMAGE_URI}" .

SECRET_FLAG=()
if [[ -n "${GEMINI_API_KEY:-}" ]]; then
  SECRET_FLAG=(--set-secrets "GEMINI_API_KEY=coginfera-gemini-api-key:latest")
fi

gcloud run deploy "${SERVICE_NAME}" \
  --image "${IMAGE_URI}" \
  --region "${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --set-env-vars "LLM_PROVIDER=gemini,GEMINI_MODEL=${GEMINI_MODEL},GCP_ENABLED=true,GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},GCP_GCS_BUCKET=${BUCKET_NAME}" \
  "${SECRET_FLAG[@]}"

gcloud run jobs deploy "${EVAL_JOB_NAME}" \
  --image "${IMAGE_URI}" \
  --region "${REGION}" \
  --memory 2Gi \
  --cpu 2 \
  --command "python" \
  --args "-m,evals.retrieval_ablation,--dataset,smoke,--lightweight,--log-mlflow,--min-recall-at-10,0.70" \
  --set-env-vars "GCP_ENABLED=true,GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},GCP_GCS_BUCKET=${BUCKET_NAME}"
