"""Проверки API через TestClient, без MLflow и реальной модели."""

import logging
from collections.abc import Iterator
from typing import cast
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from src.api import main as api
from src.ml.common import FEATURE_NAMES, MODEL_NAME, ProbabilityModel


@pytest.fixture
def payload() -> dict[str, float | int]:
    return {
        "amount": 45000.0,
        "tx_count_1h": 3,
        "tx_sum_1h": 120000.0,
        "tx_sum_24h": 500000.0,
        "tx_count_24h": 20,
        "avg_amount_7d": 25000.0,
        "is_new_merchant": 1,
        "hour_of_day": 3,
        "day_of_week": 2,
    }


@pytest.fixture
def mock_model() -> MagicMock:
    model: MagicMock = MagicMock()
    model.predict_proba.return_value = [[0.8, 0.2]]
    model.feature_name_ = list(FEATURE_NAMES)
    return model


@pytest.fixture
def unloaded_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("MODEL_STAGE", "Staging")
    monkeypatch.setenv("FRAUD_THRESHOLD", "0.5")
    monkeypatch.setattr(
        api, "load_registry_model", MagicMock(side_effect=RuntimeError("нет модели"))
    )
    with TestClient(api.create_app()) as client:
        yield client


@pytest.fixture
def loaded_client(monkeypatch: pytest.MonkeyPatch, mock_model: MagicMock) -> Iterator[TestClient]:
    monkeypatch.setenv("MODEL_STAGE", "Staging")
    monkeypatch.setenv("FRAUD_THRESHOLD", "0.5")
    monkeypatch.setattr(
        api,
        "load_registry_model",
        MagicMock(return_value=api.LoadedModel(cast(ProbabilityModel, mock_model), "7")),
    )
    with TestClient(api.create_app()) as client:
        yield client


def test_health_without_model(unloaded_client: TestClient) -> None:
    response = unloaded_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": False}


def test_score_without_model(unloaded_client: TestClient, payload: dict[str, float | int]) -> None:
    assert unloaded_client.post("/score", json=payload).status_code == 503


@pytest.mark.parametrize(
    ("field", "value"),
    [("amount", 0), ("amount", -1), ("hour_of_day", 25), ("tx_count_1h", -1)],
)
def test_invalid_score_request(
    unloaded_client: TestClient, payload: dict[str, float | int], field: str, value: int
) -> None:
    payload[field] = value

    assert unloaded_client.post("/score", json=payload).status_code == 422


def test_score_with_model_and_feature_order(
    loaded_client: TestClient,
    mock_model: MagicMock,
    payload: dict[str, float | int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    response = loaded_client.post("/score", json=payload)

    assert response.status_code == 200
    assert response.json() == {
        "risk_score": 0.2,
        "is_fraud_predicted": False,
        "model_version": "7",
    }
    request_id: str = response.headers["X-Request-ID"]
    assert str(UUID(request_id)) == request_id
    assert f"request_id={request_id}" in caplog.text
    mock_model.predict_proba.assert_called_once_with(
        [[45000.0, 3.0, 120000.0, 500000.0, 20.0, 25000.0, 1.0, 3.0, 2.0]]
    )
    assert loaded_client.get("/health").json()["model_loaded"] is True


def test_non_finite_model_score_returns_503(
    loaded_client: TestClient, mock_model: MagicMock, payload: dict[str, float | int]
) -> None:
    mock_model.predict_proba.return_value = [[0.0, float("nan")]]

    assert loaded_client.post("/score", json=payload).status_code == 503


def test_threshold_is_read_from_environment(
    monkeypatch: pytest.MonkeyPatch, mock_model: MagicMock, payload: dict[str, float | int]
) -> None:
    monkeypatch.setenv("FRAUD_THRESHOLD", "0.1")
    monkeypatch.setenv("MODEL_STAGE", "Production")
    monkeypatch.setattr(
        api,
        "load_registry_model",
        MagicMock(return_value=api.LoadedModel(cast(ProbabilityModel, mock_model), "7")),
    )

    with TestClient(api.create_app()) as client:
        assert client.post("/score", json=payload).json()["is_fraud_predicted"] is True


def test_batch_uses_one_inference_call(
    loaded_client: TestClient, mock_model: MagicMock, payload: dict[str, float | int]
) -> None:
    mock_model.predict_proba.return_value = [[0.8, 0.2], [0.1, 0.9]]
    response = loaded_client.post("/score/batch", json={"transactions": [payload, payload]})
    assert response.status_code == 200
    assert [row["risk_score"] for row in response.json()["predictions"]] == [0.2, 0.9]
    assert [row["is_fraud_predicted"] for row in response.json()["predictions"]] == [False, True]
    mock_model.predict_proba.assert_called_once()
    assert len(mock_model.predict_proba.call_args.args[0]) == 2


@pytest.mark.parametrize("size", [0, 257])
def test_batch_rejects_invalid_size(
    loaded_client: TestClient, mock_model: MagicMock, payload: dict[str, float | int], size: int
) -> None:
    response = loaded_client.post("/score/batch", json={"transactions": [payload] * size})
    assert response.status_code == 422
    mock_model.predict_proba.assert_not_called()


def test_batch_without_model(unloaded_client: TestClient, payload: dict[str, float | int]) -> None:
    assert unloaded_client.post("/score/batch", json={"transactions": [payload]}).status_code == 503


def test_batch_prediction_count_must_match(
    loaded_client: TestClient, mock_model: MagicMock, payload: dict[str, float | int]
) -> None:
    mock_model.predict_proba.return_value = [[0.8, 0.2]]
    assert (
        loaded_client.post("/score/batch", json={"transactions": [payload, payload]}).status_code
        == 503
    )


def test_onnx_backend_does_not_fall_back_to_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_BACKEND", "onnx")
    monkeypatch.delenv("MODEL_ARTIFACT_DIR", raising=False)
    registry = MagicMock()
    monkeypatch.setattr(api, "load_registry_model", registry)
    with TestClient(api.create_app()) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.get("/metadata").json()["backend"] == "onnx"
    registry.assert_not_called()


def test_registry_resolves_stage_to_immutable_version(
    monkeypatch: pytest.MonkeyPatch, mock_model: MagicMock
) -> None:
    client: MagicMock = MagicMock()
    client.get_latest_versions.return_value = [MagicMock(version="7")]
    monkeypatch.setattr(api, "MlflowClient", MagicMock(return_value=client))
    flow: MagicMock = MagicMock()
    flow.lightgbm.load_model.return_value = mock_model
    monkeypatch.setattr(api, "mlflow", flow)

    loaded: api.LoadedModel = api.load_registry_model("http://mlflow.invalid:5000", "Staging")

    assert loaded.version == "7"
    client.get_latest_versions.assert_called_once_with(MODEL_NAME, stages=["Staging"])
    flow.lightgbm.load_model.assert_called_once_with(f"models:/{MODEL_NAME}/7")


def test_registry_can_select_dataset_model_without_changing_default(
    monkeypatch: pytest.MonkeyPatch, mock_model: MagicMock
) -> None:
    monkeypatch.setenv("MODEL_NAME", "fraud-lightgbm-sparkov")
    client = MagicMock()
    client.get_latest_versions.return_value = [MagicMock(version="1")]
    monkeypatch.setattr(api, "MlflowClient", MagicMock(return_value=client))
    flow = MagicMock()
    flow.lightgbm.load_model.return_value = mock_model
    monkeypatch.setattr(api, "mlflow", flow)

    loaded = api.load_registry_model("http://mlflow.invalid:5000", "Staging")

    assert loaded.version == "1"
    assert MODEL_NAME == "fraud-lightgbm"
    client.get_latest_versions.assert_called_once_with("fraud-lightgbm-sparkov", stages=["Staging"])
    flow.lightgbm.load_model.assert_called_once_with("models:/fraud-lightgbm-sparkov/1")
