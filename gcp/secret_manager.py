"""
CogInfera v2 — Optional GCP Secret Manager Helper

Fetches secrets (such as GEMINI_API_KEY) from GCP Secret Manager when deployed
on Cloud Run / Cloud Run Jobs without a local `.env` file.
"""

from __future__ import annotations

import config


def get_secret(
    secret_name: str = config.GCP_SECRET_NAME,
    project_id: str = config.GCP_PROJECT_ID,
    version: str = "latest",
) -> str:
    """Retrieve a secret value from Google Cloud Secret Manager."""
    from google.cloud import secretmanager

    client = secretmanager.SecretManagerServiceClient()
    name = f"projects/{project_id}/secrets/{secret_name}/versions/{version}"
    response = client.access_secret_version(request={"name": name})
    return response.payload.data.decode("utf-8").strip()
