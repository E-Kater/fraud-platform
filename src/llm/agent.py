"""Объяснение скоринга через RAG и vLLM с локальным fallback."""

import asyncio
import hashlib
import json
import logging
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Literal, Protocol, cast

from pydantic import BaseModel, JsonValue, ValidationError

from src.llm import rag, vllm_client
from src.llm.guardrails import RISK_CATEGORIES, SafeValue, output_allowed, sanitize_transaction
from src.llm.knowledge import Rule, incidents, rules
from src.llm.vllm_client import LLMUnavailableError

logger = logging.getLogger(__name__)
CACHE_TTL = 3600
PROMPT_VERSION = "1"


class ExplanationResult(BaseModel):
    explanation: str
    rules_used: list[str]
    cached: bool = False
    guardrail_triggered: bool = False
    backend: Literal["vllm", "fallback"]


class CacheUnavailableError(RuntimeError):
    """Redis-кэш временно недоступен."""


class RedisCache(Protocol):
    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, *, ex: int) -> bool: ...

    async def ping(self) -> bool: ...


def redis_url() -> str:
    return os.getenv("LLM_REDIS_URL", "redis://localhost:6379/1")


@asynccontextmanager
async def cache_client() -> AsyncIterator[RedisCache]:
    try:
        from redis.asyncio import Redis
        from redis.exceptions import RedisError
    except ImportError as exc:
        raise CacheUnavailableError from exc

    try:
        async with Redis.from_url(
            redis_url(), socket_connect_timeout=1, socket_timeout=1, decode_responses=True
        ) as client:
            yield cast(RedisCache, client)
    except RedisError as exc:
        raise CacheUnavailableError from exc


def matched_rules(transaction: Mapping[str, SafeValue]) -> list[Rule]:
    def number(key: str, default: float = 0) -> float:
        value = transaction.get(key, default)
        return float(value) if isinstance(value, (int, float)) else default

    amount = number("amount")
    hour = number("hour_of_day", -1)
    day = number("day_of_week", -1)
    count_hour = number("tx_count_1h")
    count_day = number("tx_count_24h")
    average = number("avg_amount_7d", -1)
    new_merchant = number("is_new_merchant") == 1
    rub = transaction.get("currency", "RUB") == "RUB"
    applicable = {
        "R001": rub and 0 <= hour <= 5 and amount >= 50_000,
        "R002": rub and new_merchant and amount >= 30_000,
        "R003": count_hour >= 8,
        "R004": rub and number("tx_sum_1h") >= 150_000,
        "R005": transaction.get("merchant_category") in RISK_CATEGORIES,
        "R006": rub and amount >= 10_000 and 0 < average <= amount / 5,
        "R007": count_day >= 40,
        "R008": rub and number("tx_sum_24h") >= 350_000,
        "R009": rub and 0 < amount <= 500 and count_hour >= 5,
        "R010": rub and new_merchant and average == 0 and amount >= 5_000,
        "R011": rub and day in {0, 6} and amount >= 100_000,
        "R012": 4 <= count_hour <= count_day and count_hour >= 0.75 * count_day,
    }
    return [rule for rule in rules() if applicable[rule.id]]


def fallback(
    score: float | None, matched: list[Rule], *, blocked: bool = False
) -> ExplanationResult:
    details = (
        "Сработали учебные правила: " + "; ".join(rule.title for rule in matched) + "."
        if matched
        else "Переданных признаков недостаточно, чтобы привязать оценку к правилу."
    )
    score_text = (
        f"Оценка риска: {score:.1%}." if score is not None else "Оценка скоринга отсутствует."
    )
    return ExplanationResult(
        explanation=f"{score_text} {details} Для решения нужна проверка.",
        rules_used=[rule.id for rule in matched],
        guardrail_triggered=blocked,
        backend="fallback",
    )


async def explain(
    transaction: dict[str, JsonValue], risk_score: float | None, *, activity_summary: str = ""
) -> ExplanationResult:
    sanitized = sanitize_transaction(transaction)
    if activity_summary:
        sanitized.setdefault("currency", "UNKNOWN")
    matched = matched_rules(sanitized)
    facts = json.dumps(sanitized, ensure_ascii=False, sort_keys=True)

    try:
        if activity_summary:
            hits = await asyncio.to_thread(rag.retrieve, facts, k=len(rules()) + len(incidents()))
        else:
            hits = await asyncio.to_thread(rag.retrieve, facts)
        found = {hit["id"] for hit in hits}
        matched_ids = {rule.id for rule in matched}
        examples = [
            item.document()
            for item in incidents()
            if item.id in found and matched_ids.intersection(item.rule_ids)
        ][:2]
        relevant = sorted(
            matched, key=lambda rule: (rule.id not in found, rule.severity != "high")
        )[:4]
    except Exception as exc:
        logger.info("Контекст Qdrant недоступен: %s", type(exc).__name__)
        relevant, examples = [], []

    rule_ids = [rule.id for rule in relevant]
    score_text = (
        f"Оценка риска: {risk_score:.1%}."
        if risk_score is not None
        else "Оценка скоринга отсутствует."
    )
    prompt = (
        f"{activity_summary}Признаки: {facts}\n{score_text}\n"
        "Правила, чьи условия выполнены: "
        + ("; ".join(rule.document() for rule in relevant) or "нет контекста")
        + "\nУчебные примеры, не относящиеся к текущей операции: "
        + ("; ".join(examples) or "нет контекста")
    )
    cache_input = json.dumps(
        [PROMPT_VERSION, vllm_client.base_url(), vllm_client.model_name(), risk_score, prompt],
        ensure_ascii=False,
    )
    key = "fraud:explain:" + hashlib.sha256(cache_input.encode()).hexdigest()

    try:
        async with cache_client() as cache:
            cached = await cache.get(key)
            if cached:
                try:
                    result = ExplanationResult.model_validate_json(cached)
                except ValidationError:
                    logger.warning("Повреждённая запись кэша объяснений")
                else:
                    if (
                        result.backend == "vllm"
                        and result.rules_used == rule_ids
                        and output_allowed(result.explanation, rule_ids)
                    ):
                        return result.model_copy(update={"cached": True})

            try:
                explanation = await vllm_client.generate(prompt)
            except LLMUnavailableError:
                logger.info("vLLM недоступен, использованы учебные правила")
                return fallback(risk_score, matched)
            if not output_allowed(explanation, rule_ids):
                logger.info("Ответ vLLM отклонён фильтром")
                return fallback(risk_score, matched, blocked=True)

            result = ExplanationResult(explanation=explanation, rules_used=rule_ids, backend="vllm")
            await cache.set(key, result.model_dump_json(), ex=CACHE_TTL)
            return result
    except CacheUnavailableError:
        logger.info("Redis недоступен, использованы учебные правила")
        return fallback(risk_score, matched)
