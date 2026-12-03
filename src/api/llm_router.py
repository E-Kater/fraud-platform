"""Объяснения оценок скоринга и диагностика сервисов."""

import asyncio
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException, Path
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from src.llm import agent, clickhouse, rag, vllm_client
from src.llm.agent import ExplanationResult
from src.llm.guardrails import sanitize_transaction

router = APIRouter(tags=["llm"])


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    transaction: dict[str, JsonValue] = Field(max_length=100)
    risk_score: float = Field(ge=0, le=1)


class LLMHealth(BaseModel):
    status: Literal["ok"] = "ok"
    vllm_available: bool
    qdrant_available: bool
    redis_available: bool


class UserVerdict(BaseModel):
    verdict: Literal["review_required", "no_signal", "insufficient_data"]
    latest_risk_score: float | None
    latest_scoring_flag: bool | None
    tx_count_1h: int
    tx_count_24h: int
    explanation: ExplanationResult


async def http_ready(client: httpx.AsyncClient, url: str) -> bool:
    try:
        return (await client.get(url)).is_success
    except httpx.HTTPError:
        return False


async def redis_ready() -> bool:
    try:
        async with agent.cache_client() as cache:
            return bool(await cache.ping())
    except agent.CacheUnavailableError:
        return False


@router.post("/explain")
async def explain(payload: ExplainRequest) -> ExplanationResult:
    return await agent.explain(payload.transaction, payload.risk_score)


@router.get("/llm/users/{user_id}/verdict")
async def user_verdict(user_id: str = Path(min_length=1, max_length=128)) -> UserVerdict:
    try:
        activity = await clickhouse.fetch_user_activity(user_id)
    except (httpx.HTTPError, ValidationError) as exc:
        raise HTTPException(503, "Данные ClickHouse временно недоступны") from exc
    if activity is None:
        raise HTTPException(404, "Транзакции пользователя не найдены")

    features = activity.rule_features()
    sanitized = sanitize_transaction(features)
    sanitized.setdefault("currency", "UNKNOWN")
    verdict: Literal["review_required", "no_signal", "insufficient_data"]
    if activity.is_fraud_predicted is True or agent.matched_rules(sanitized):
        verdict = "review_required"
        summary = "По последней операции требуется ручная проверка."
    elif activity.is_fraud_predicted is None or activity.risk_score is None:
        verdict = "insufficient_data"
        summary = "Данных скоринга по последней операции недостаточно."
    else:
        verdict = "no_signal"
        summary = "По последней операции доступные правила и скоринг не дали сигналов."

    explanation = await agent.explain(
        features,
        activity.risk_score,
        activity_summary=f"{summary} Окна активности отсчитаны от последней операции.\n",
    )
    return UserVerdict(
        verdict=verdict,
        latest_risk_score=activity.risk_score,
        latest_scoring_flag=activity.is_fraud_predicted,
        tx_count_1h=activity.tx_count_1h,
        tx_count_24h=activity.tx_count_24h,
        explanation=explanation,
    )


@router.get("/llm/health")
async def llm_health() -> LLMHealth:
    health_url = vllm_client.base_url().removesuffix("/v1") + "/health"
    async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
        vllm, qdrant, redis = await asyncio.gather(
            http_ready(client, health_url),
            http_ready(client, rag.qdrant_url() + "/readyz"),
            redis_ready(),
        )
    return LLMHealth(vllm_available=vllm, qdrant_available=qdrant, redis_available=redis)
