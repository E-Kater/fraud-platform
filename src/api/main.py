"""FastAPI-сервис скоринга с моделью из MLflow Registry."""

import logging
import math
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import cast
from uuid import uuid4

import mlflow
import mlflow.lightgbm
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from mlflow.entities.model_registry import ModelVersion
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from src.ml.common import (
    FEATURE_NAMES,
    MODEL_NAME,
    PROJECT_ROOT,
    ProbabilityModel,
    positive_probabilities,
)


class ScoreRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    amount: float = Field(gt=0)
    tx_count_1h: int = Field(ge=0)
    tx_sum_1h: float = Field(ge=0)
    tx_sum_24h: float = Field(ge=0)
    tx_count_24h: int = Field(ge=0)
    avg_amount_7d: float = Field(ge=0)
    is_new_merchant: int = Field(ge=0, le=1)
    hour_of_day: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)

    def feature_row(self) -> list[float]:
        return [float(getattr(self, name)) for name in FEATURE_NAMES]


class ScoreResponse(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    risk_score: float = Field(ge=0, le=1)
    is_fraud_predicted: bool
    model_version: str


@dataclass(frozen=True)
class LoadedModel:
    model: ProbabilityModel
    version: str


@dataclass
class ScoringState:
    model: ProbabilityModel | None
    version: str
    threshold: float


def load_registry_model(tracking_uri: str, stage: str) -> LoadedModel:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client: MlflowClient = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    versions: list[ModelVersion] = client.get_latest_versions(MODEL_NAME, stages=[stage])
    if not versions:
        raise ValueError(f"В Registry нет модели {MODEL_NAME} на стадии {stage}")
    version: str = str(versions[0].version)
    # Разрешаем stage в конкретную версию, чтобы метаданные совпадали с артефактом.
    model: object = mlflow.lightgbm.load_model(f"models:/{MODEL_NAME}/{version}")
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("В Registry ожидается LGBMClassifier с predict_proba")
    if getattr(model, "feature_name_", None) != list(FEATURE_NAMES):
        raise ValueError("Порядок фич зарегистрированной модели не совпадает с API")
    return LoadedModel(model=cast(ProbabilityModel, model), version=version)


def create_app() -> FastAPI:
    logger: logging.Logger = logging.getLogger(__name__)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        load_dotenv(PROJECT_ROOT / ".env")
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        threshold: float = float(os.getenv("FRAUD_THRESHOLD", "0.5"))
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("FRAUD_THRESHOLD должен быть конечным числом в [0, 1]")
        stage: str = os.getenv("MODEL_STAGE", "Staging")
        if stage not in ("Staging", "Production"):
            raise ValueError("MODEL_STAGE должен быть Staging или Production")
        state: ScoringState = ScoringState(model=None, version="unavailable", threshold=threshold)
        application.state.scoring = state
        try:
            loaded: LoadedModel = await run_in_threadpool(
                load_registry_model,
                os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
                stage,
            )
            state.model = loaded.model
            state.version = loaded.version
            logger.info(
                "Загружена модель %s, stage=%s, версия=%s", MODEL_NAME, stage, state.version
            )
        except Exception as exc:
            logger.warning("Модель не загружена; /score вернёт 503: %s", exc)
        try:
            yield
        finally:
            state.model = None

    application: FastAPI = FastAPI(title="fraud-platform scoring", lifespan=lifespan)

    @application.middleware("http")
    async def log_request(request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id: str = str(uuid4())
        request.state.request_id = request_id
        try:
            response: Response = await call_next(request)
        except Exception:
            logger.exception("request_id=%s | ошибка обработки запроса", request_id)
            raise
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_id=%s | %s %s | status=%d",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
        )
        return response

    @application.get("/health")
    async def health(request: Request) -> dict[str, str | bool]:
        state: ScoringState = cast(ScoringState, request.app.state.scoring)
        return {"status": "ok", "model_loaded": state.model is not None}

    @application.post("/score", response_model=ScoreResponse)
    async def score(payload: ScoreRequest, request: Request) -> ScoreResponse:
        state: ScoringState = cast(ScoringState, request.app.state.scoring)
        if state.model is None:
            raise HTTPException(status_code=503, detail="Модель не загружена")
        request_id: str = cast(str, request.state.request_id)
        try:
            scores: list[float] = await run_in_threadpool(
                positive_probabilities, state.model, [payload.feature_row()]
            )
        except Exception as exc:
            logger.exception("request_id=%s | ошибка предсказания", request_id)
            raise HTTPException(status_code=503, detail="Ошибка скоринга") from exc
        risk_score: float = scores[0]
        logger.info(
            "request_id=%s | model_version=%s | risk_score=%.4f",
            request_id,
            state.version,
            risk_score,
        )
        return ScoreResponse(
            risk_score=risk_score,
            is_fraud_predicted=risk_score >= state.threshold,
            model_version=state.version,
        )

    return application


app: FastAPI = create_app()
