"""API integration tests for FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.backend import main as backend_main
from app.backend.storage import HistoryStorage


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    temp_storage = HistoryStorage(db_path=tmp_path / "test_history.db")
    monkeypatch.setattr(backend_main, "history_storage", temp_storage)
    with TestClient(backend_main.app) as test_client:
        yield test_client


def test_health_and_model_info(client: TestClient) -> None:
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    info_resp = client.get("/api/v1/model-info")
    assert info_resp.status_code == 200
    payload = info_resp.json()
    assert "primary_metrics" in payload
    assert len(payload["benchmarks"]) >= 3


def test_predict_history_and_feedback_flow(client: TestClient) -> None:
    pred_resp = client.post(
        "/api/v1/predict",
        json={
            "title": "SHOCKING COVER-UP: Secret Cure Banned by Big Pharma!!",
            "text": (
                "BREAKING!! Whistleblowers exposed a miracle remedy that mainstream media "
                "hides from you. Share before they delete this!!"
            ),
            "save_history": True,
        },
    )
    assert pred_resp.status_code == 200
    data = pred_resp.json()
    assert data["prediction"] == "FAKE"
    record_id = data["record_id"]
    assert record_id is not None

    hist_resp = client.get("/api/v1/history")
    assert hist_resp.status_code == 200
    hist_data = hist_resp.json()
    assert hist_data["stats"]["total"] == 1
    assert hist_data["items"][0]["id"] == record_id

    fb_resp = client.post(
        f"/api/v1/history/{record_id}/feedback",
        json={"user_label": "FAKE", "note": "Confirmed hoax"},
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["user_feedback"] == "FAKE"

    del_resp = client.delete(f"/api/v1/history/{record_id}")
    assert del_resp.status_code == 200
    assert client.get("/api/v1/history").json()["stats"]["total"] == 0


def test_batch_and_csv_endpoints(client: TestClient) -> None:
    batch_resp = client.post(
        "/api/v1/predict-batch",
        json={
            "items": [
                {
                    "title": "Senate Passes Water Infrastructure Bill",
                    "text": "Lawmakers approved funding for municipal water upgrades according to budget analysts.",
                },
                {
                    "title": "EXPOSED: Banks Locking All Vaults Friday!!",
                    "text": "BREAKING!! Withdraw your money now before global elites delete cash forever!!",
                },
            ]
        },
    )
    assert batch_resp.status_code == 200
    b_data = batch_resp.json()
    assert b_data["total"] == 2

    csv_bytes = (
        "title,text\n"
        "\"Treasury Auction Steady\",\"The Treasury Department sold ten-year notes at 4.18 percent yield on Tuesday.\"\n"
        "\"MIRACLE CURE EXPOSED!!\",\"Big Pharma doesn't want you to know this 100% guaranteed cure!!\"\n"
    ).encode("utf-8")

    csv_resp = client.post(
        "/api/v1/predict-csv",
        files={"file": ("articles.csv", csv_bytes, "text/csv")},
    )
    assert csv_resp.status_code == 200
    assert csv_resp.json()["total"] == 2
