"""Smoke-тесты для уже запущенного API-контейнера."""

from collections.abc import Iterator
from typing import Any

import httpx
import pytest

BASE_URL: str = "http://localhost:8000"


@pytest.fixture(scope="module")
def api_client() -> Iterator[httpx.Client]:
    client: httpx.Client = httpx.Client(base_url=BASE_URL, timeout=5.0)
    try:
        response: httpx.Response = client.get("/health")
    except httpx.HTTPError:
        client.close()
        pytest.skip("API not running")
    if response.status_code != 200:
        client.close()
        pytest.skip("API not running")
    yield client
    client.close()


@pytest.fixture
def score_payload() -> dict[str, float | int]:
    return {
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


@pytest.mark.docker
def test_health_model_loaded(api_client: httpx.Client) -> None:
    response: httpx.Response = api_client.get("/health")

    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


@pytest.mark.docker
def test_score_explicit_fraud(
    api_client: httpx.Client, score_payload: dict[str, float | int]
) -> None:
    response: httpx.Response = api_client.post("/score", json=score_payload)

    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["risk_score"] > 0.5
    assert body["is_fraud_predicted"] is True


@pytest.mark.docker
def test_score_normal_transaction(
    api_client: httpx.Client, score_payload: dict[str, float | int]
) -> None:
    score_payload.update(
        amount=1000,
        tx_count_1h=2,
        hour_of_day=14,
    )
    response: httpx.Response = api_client.post("/score", json=score_payload)

    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["risk_score"] < 0.5
    assert body["is_fraud_predicted"] is False
