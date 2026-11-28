"""Tests for FastAPI v2 endpoints and optional GCP GCS storage sync."""

from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from api.main import app
from gcp.storage import GCSStorage


def test_fastapi_health_ready_and_metrics():
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["version"] == "2.0.0"

    r_ready = client.get("/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["ready"] is True

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "coginfera_http_requests_total" in r_metrics.text


def test_gcs_storage_disabled_is_noop(tmp_path):
    sample = tmp_path / "latest_eval.json"
    sample.write_text("{}", encoding="utf-8")

    gcs = GCSStorage(enabled=False)
    assert gcs.upload_eval_artifacts({"latest": str(sample)}) == []
    assert gcs.download_index_artifacts() == []


def test_gcs_storage_enabled_uploads_with_mock_client(tmp_path):
    sample = tmp_path / "latest_eval.json"
    sample.write_text('{"ok": true}', encoding="utf-8")

    mock_blob = MagicMock()
    mock_bucket = MagicMock()
    mock_bucket.blob.return_value = mock_blob
    mock_client = MagicMock()
    mock_client.bucket.return_value = mock_bucket

    gcs = GCSStorage(
        bucket_name="coginfera-geminisprints26blr-3913",
        prefix="coginfera",
        project_id="geminisprints26blr-3913",
        enabled=True,
        client=mock_client,
    )
    uploaded = gcs.upload_eval_artifacts({"latest": str(sample)})
    assert uploaded == ["gs://coginfera-geminisprints26blr-3913/coginfera/evals/latest_eval.json"]
    mock_blob.upload_from_filename.assert_called_once_with(str(sample))
