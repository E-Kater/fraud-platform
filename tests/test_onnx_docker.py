"""Smoke check for the optional api-onnx container on port 8010."""

import httpx
import pytest

pytestmark = pytest.mark.docker


def test_onnx_container_single_and_batch() -> None:
    payload = {
        "amount": 49000,
        "tx_count_1h": 0,
        "tx_sum_1h": 0,
        "tx_sum_24h": 0,
        "tx_count_24h": 0,
        "avg_amount_7d": 0,
        "is_new_merchant": 1,
        "hour_of_day": 3,
        "day_of_week": 2,
    }
    with httpx.Client(base_url="http://localhost:8010", timeout=10) as client:
        try:
            health = client.get("/health")
        except httpx.HTTPError:
            pytest.skip(
                "ONNX API not running: docker compose --profile onnx up -d --build api-onnx"
            )
        health.raise_for_status()
        assert health.json()["model_loaded"] is True
        metadata = client.get("/metadata").json()
        assert metadata["backend"] == "onnx"
        response = client.post("/score", json=payload)
        response.raise_for_status()
        single = response.json()
        response = client.post("/score/batch", json={"transactions": [payload, payload]})
        response.raise_for_status()
        assert response.json()["predictions"] == [single, single]
        assert single["model_version"] == metadata["model_version"]
        assert 0 <= single["risk_score"] <= 1
