"""
CogInfera v2 — Optional Google Cloud Storage (GCS) Sync

Persists FAISS indexes, chunk metadata, document hierarchy, and evaluation
artifacts to GCS when `GCP_ENABLED=true` so stateless Cloud Run instances
retain state across cold starts. Cleanly no-ops when `GCP_ENABLED=false`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

import config


class GCSStorage:
    """Optional GCS storage sync for CogInfera indexes and eval reports."""

    INDEX_FILES = (
        ("faiss.index", config.FAISS_INDEX_PATH),
        ("chunks.json", config.CHUNKS_PATH),
        ("hierarchy.json", config.HIERARCHY_PATH),
    )

    def __init__(
        self,
        bucket_name: str | None = None,
        prefix: str | None = None,
        project_id: str | None = None,
        enabled: bool | None = None,
        client=None,
    ):
        self.enabled = config.GCP_ENABLED if enabled is None else enabled
        self.bucket_name = bucket_name or config.GCP_GCS_BUCKET
        self.prefix = (prefix or config.GCP_GCS_PREFIX).strip("/")
        self.project_id = project_id or config.GCP_PROJECT_ID
        self._client = client

    def _get_bucket(self):
        if self._client is None:
            from google.cloud import storage

            self._client = storage.Client(project=self.project_id)
        return self._client.bucket(self.bucket_name)

    def _blob_path(self, sub_path: str) -> str:
        return f"{self.prefix}/{sub_path.lstrip('/')}"

    def upload_file(self, local_path: str, remote_subpath: str) -> bool:
        if not self.enabled or not os.path.isfile(local_path):
            return False
        bucket = self._get_bucket()
        blob = bucket.blob(self._blob_path(remote_subpath))
        blob.upload_from_filename(local_path)
        return True

    def download_file(self, remote_subpath: str, local_path: str) -> bool:
        if not self.enabled:
            return False
        bucket = self._get_bucket()
        blob = bucket.blob(self._blob_path(remote_subpath))
        if not blob.exists():
            return False
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        blob.download_to_filename(local_path)
        return True

    def upload_index_artifacts(self) -> list[str]:
        """Upload FAISS index, chunks, and hierarchy JSON to GCS."""
        if not self.enabled:
            return []
        uploaded = []
        for filename, local_path in self.INDEX_FILES:
            if self.upload_file(local_path, f"index/{filename}"):
                uploaded.append(f"gs://{self.bucket_name}/{self._blob_path(f'index/{filename}')}")
        return uploaded

    def download_index_artifacts(self) -> list[str]:
        """Download FAISS index, chunks, and hierarchy JSON from GCS if present."""
        if not self.enabled:
            return []
        downloaded = []
        for filename, local_path in self.INDEX_FILES:
            if self.download_file(f"index/{filename}", local_path):
                downloaded.append(local_path)
        return downloaded

    def upload_eval_artifacts(self, artifact_paths: Mapping[str, str]) -> list[str]:
        """Upload retrieval ablation JSON/Markdown/history reports to GCS."""
        if not self.enabled:
            return []
        uploaded = []
        for _, local_path in artifact_paths.items():
            if local_path and os.path.isfile(local_path):
                fname = os.path.basename(local_path)
                if self.upload_file(local_path, f"evals/{fname}"):
                    uploaded.append(f"gs://{self.bucket_name}/{self._blob_path(f'evals/{fname}')}")
        return uploaded
