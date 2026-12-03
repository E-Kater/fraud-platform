"""FastAPI-сервис скоринга с моделью из MLflow Registry."""

import logging
import math
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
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

from src.api.features_router import router as features_router
from src.api.llm_router import router as llm_router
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


class ScoreBatchRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    transactions: list[ScoreRequest] = Field(min_length=1, max_length=256)


class ScoreBatchResponse(BaseModel):
    predictions: list[ScoreResponse]


@dataclass(frozen=True)
class LoadedModel:
    model: ProbabilityModel
    version: str


@dataclass
class ScoringState:
    model: ProbabilityModel | None
    version: str
    threshold: float
    backend: str = "lightgbm"


def load_registry_model(tracking_uri: str, stage: str) -> LoadedModel:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client: MlflowClient = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    model_name = os.getenv("MODEL_NAME", MODEL_NAME)
    versions: list[ModelVersion] = client.get_latest_versions(model_name, stages=[stage])
    if not versions:
        raise ValueError(f"В Registry нет модели {model_name} на стадии {stage}")
    version: str = str(versions[0].version)
    # Разрешаем stage в конкретную версию, чтобы метаданные совпадали с артефактом.
    model: object = mlflow.lightgbm.load_model(f"models:/{model_name}/{version}")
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
        logger.setLevel(os.getenv("SCORING_LOG_LEVEL", "INFO").upper())
        threshold: float = float(os.getenv("FRAUD_THRESHOLD", "0.5"))
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("FRAUD_THRESHOLD должен быть конечным числом в [0, 1]")
        stage: str = os.getenv("MODEL_STAGE", "Staging")
        if stage not in ("Staging", "Production"):
            raise ValueError("MODEL_STAGE должен быть Staging или Production")
        backend: str = os.getenv("INFERENCE_BACKEND", "lightgbm")
        if backend not in ("lightgbm", "onnx", "triton"):
            raise ValueError("INFERENCE_BACKEND должен быть lightgbm, onnx или triton")
        directory: str | None = os.getenv("MODEL_ARTIFACT_DIR")
        state: ScoringState = ScoringState(
            model=None, version="unavailable", threshold=threshold, backend=backend
        )
        application.state.scoring = state
        try:
            loaded: LoadedModel
            if directory:
                from src.ml.inference import load_artifact_model

                model, version = await run_in_threadpool(
                    load_artifact_model,
                    backend,
                    Path(directory),
                    int(os.getenv("INFERENCE_THREADS", "1")),
                    os.getenv("TRITON_URL", "http://localhost:8001"),
                )
                loaded = LoadedModel(model, version)
            elif backend != "lightgbm":
                raise ValueError("Для ONNX/Triton задайте MODEL_ARTIFACT_DIR")
            else:
                loaded = await run_in_threadpool(
                    load_registry_model,
                    os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
                    stage,
                )
            state.model = loaded.model
            state.version = loaded.version
            logger.info(
                "Загружена модель %s, stage=%s, версия=%s",
                os.getenv("MODEL_NAME", MODEL_NAME),
                stage,
                state.version,
            )
        except Exception as exc:
            logger.warning("Модель не загружена; /score вернёт 503: %s", exc)
        try:
            yield
        finally:
            close = getattr(state.model, "close", None)
            if callable(close):
                await run_in_threadpool(close)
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

    @application.get("/metadata")
    async def metadata(request: Request) -> dict[str, str | int | list[str]]:
        state: ScoringState = cast(ScoringState, request.app.state.scoring)
        return {
            "backend": state.backend,
            "model_version": state.version,
            "feature_names": list(FEATURE_NAMES),
            "max_batch_size": 256,
        }

    async def predict(request: Request, rows: list[list[float]]) -> list[ScoreResponse]:
        state: ScoringState = cast(ScoringState, request.app.state.scoring)
        if state.model is None:
            raise HTTPException(status_code=503, detail="Модель не загружена")
        request_id: str = cast(str, request.state.request_id)
        try:
            scores: list[float] = await run_in_threadpool(positive_probabilities, state.model, rows)
        except Exception as exc:
            logger.exception("request_id=%s | ошибка предсказания", request_id)
            raise HTTPException(status_code=503, detail="Ошибка скоринга") from exc
        logger.info(
            "request_id=%s | model_version=%s | batch_size=%d",
            request_id,
            state.version,
            len(rows),
        )
        return [
            ScoreResponse(
                risk_score=risk_score,
                is_fraud_predicted=risk_score >= state.threshold,
                model_version=state.version,
            )
            for risk_score in scores
        ]

    @application.post("/score", response_model=ScoreResponse)
    async def score(payload: ScoreRequest, request: Request) -> ScoreResponse:
        return (await predict(request, [payload.feature_row()]))[0]

    @application.post("/score/batch", response_model=ScoreBatchResponse)
    async def score_batch(payload: ScoreBatchRequest, request: Request) -> ScoreBatchResponse:
        return ScoreBatchResponse(
            predictions=await predict(
                request, [item.feature_row() for item in payload.transactions]
            )
        )

    application.include_router(features_router)
    application.include_router(llm_router)
    return application


app: FastAPI = create_app()
