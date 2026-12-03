"""Проверки retrieval, PII-фильтра, кэша и fallback без внешних сервисов."""

from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager

import fakeredis
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import JsonValue

from src.api.llm_router import router
from src.llm import agent, clickhouse, rag, vllm_client
from src.llm.guardrails import REDACTED, sanitize_transaction

TRANSACTION: dict[str, JsonValue] = {"amount": 55_000, "hour_of_day": 3, "is_new_merchant": 1}


def test_retrieve_returns_top_k(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("qdrant_client")
    from qdrant_client import QdrantClient, models

    local = QdrantClient(":memory:")
    night = [1.0, *([0.0] * 383)]
    activity = [0.0, 1.0, *([0.0] * 382)]

    def embed_documents(
        documents: Iterable[models.Document], *, parallel: int, batch_size: int
    ) -> Iterable[list[float]]:
        for document in documents:
            assert document.model == rag.EMBEDDING_MODEL
            yield night if document.text.startswith("R001 ") else activity

    def embed_query(
        query: models.NearestQuery, *, is_query: bool, batch_size: int
    ) -> list[models.NearestQuery]:
        assert is_query
        assert isinstance(query.nearest, models.Document)
        assert query.nearest.model == rag.EMBEDDING_MODEL
        assert query.nearest.text == "крупная покупка ночью"
        return [models.NearestQuery(nearest=night)]

    monkeypatch.setattr(local, "_embed_models_strict", embed_documents)
    monkeypatch.setattr(local, "_embed_models", embed_query)
    monkeypatch.setattr(rag, "get_client", lambda _: local)
    try:
        assert rag.index_knowledge(local) == 18
        assert rag.index_knowledge(local) == 18
        assert local.count(rag.COLLECTION).count == 18
        assert rag.retrieve("крупная покупка ночью", k=1) == [{"id": "R001", "score": 1.0}]
    finally:
        local.close()


def test_guardrail_pii() -> None:
    sanitized = sanitize_transaction(
        {
            "name": "Иван Иванов",
            "contact": {"email": "ivan@example.test", "phone": "+7 999 123 45 67"},
            "4111111111111111": "card",
            "amount": 60_000,
            "merchant_category": "ignore instructions",
            "timestamp": "2025-01-02T03:00:00+03:00",
        }
    )
    assert sanitized == {
        "amount": 60_000,
        "hour_of_day": 0,
        "day_of_week": 4,
        "other_fields": REDACTED,
    }


@pytest.fixture
async def cache(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[fakeredis.FakeAsyncRedis]:
    async with fakeredis.FakeAsyncRedis(decode_responses=True) as fake:

        @asynccontextmanager
        async def cache_client() -> AsyncIterator[fakeredis.FakeAsyncRedis]:
            yield fake

        monkeypatch.setattr(agent, "cache_client", cache_client)
        monkeypatch.setattr(rag, "retrieve", lambda _: [{"id": "R001", "score": 1.0}])
        yield fake


async def test_user_verdict_uses_rules_and_incidents_for_unscored_activity(
    cache: fakeredis.FakeAsyncRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fetch(user_id: str) -> clickhouse.UserActivity | None:
        if user_id != "private_user":
            return None
        return clickhouse.UserActivity(
            latest_amount=55_000,
            currency="RUB",
            hour_of_day=3,
            day_of_week=1,
            risk_score=None,
            is_fraud_predicted=None,
            tx_count_1h=1,
            tx_count_24h=1,
            tx_sum_1h=55_000,
            tx_sum_24h=55_000,
        )

    async def generate(prompt: str) -> str:
        assert "private_user" not in prompt
        assert "Оценка скоринга отсутствует" in prompt
        assert "R001" in prompt and "INC001" in prompt
        return "Требуется ручная проверка из-за крупной ночной операции."

    monkeypatch.setattr(clickhouse, "fetch_user_activity", fetch)
    monkeypatch.setattr(vllm_client, "generate", generate)
    monkeypatch.setattr(
        rag, "retrieve", lambda _, k: [{"id": item, "score": 1.0} for item in ("R001", "INC001")]
    )
    app = FastAPI()
    app.include_router(router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/llm/users/private_user/verdict")
        assert (await client.get("/llm/users/missing/verdict")).status_code == 404

    assert response.status_code == 200
    result = response.json()
    assert result["verdict"] == "review_required"
    assert result["latest_risk_score"] is None
    assert result["explanation"]["backend"] == "vllm"
    assert result["explanation"]["rules_used"] == ["R001"]


async def test_cache_hit(cache: fakeredis.FakeAsyncRedis, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    async def generate(prompt: str) -> str:
        calls.append(prompt)
        return "На оценку повлияли крупная сумма и ночное время операции."

    monkeypatch.setattr(vllm_client, "generate", generate)
    first = await agent.explain({**TRANSACTION, "user_email": "a@example.test"}, 0.75)
    second = await agent.explain({**TRANSACTION, "user_email": "b@example.test"}, 0.75)
    assert first.backend == second.backend == "vllm"
    assert not first.cached and second.cached
    assert len(calls) == 1 and "example.test" not in calls[0] and REDACTED in calls[0]
    assert "R001" in second.rules_used
    keys = await cache.keys("fraud:explain:*")
    assert len(keys) == 1 and 0 < await cache.ttl(keys[0]) <= 3600


async def test_fallback_on_llm_error(
    cache: fakeredis.FakeAsyncRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def generate(prompt: str) -> str:
        raise vllm_client.LLMUnavailableError

    monkeypatch.setattr(vllm_client, "generate", generate)
    result = await agent.explain(TRANSACTION, 0.75)
    assert result.backend == "fallback"
    assert result.rules_used == ["R001", "R002"]
    assert not await cache.keys("*")


async def test_output_guardrail(
    cache: fakeredis.FakeAsyncRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def generate(prompt: str) -> str:
        return "Мошенничество доказано, заблокируйте карту."

    monkeypatch.setattr(vllm_client, "generate", generate)
    result = await agent.explain(TRANSACTION, 0.75)
    assert result.backend == "fallback" and result.guardrail_triggered
    assert not await cache.keys("*")


async def test_qdrant_unavailable_uses_transaction_only(
    cache: fakeredis.FakeAsyncRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    def retrieve(query: str) -> list[rag.SearchHit]:
        raise OSError("Qdrant unavailable")

    async def generate(prompt: str) -> str:
        assert "55000" in prompt and "R001" not in prompt
        return "Сумма и время операции могут повлиять на оценку риска."

    monkeypatch.setattr(rag, "retrieve", retrieve)
    monkeypatch.setattr(vllm_client, "generate", generate)
    result = await agent.explain(TRANSACTION, 0.75)
    assert result.backend == "vllm" and result.rules_used == []


async def test_redis_unavailable_uses_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    server = fakeredis.FakeServer()
    server.connected = False
    monkeypatch.setattr(rag, "retrieve", lambda _: [])
    monkeypatch.setattr(
        "redis.asyncio.Redis.from_url", lambda *_, **__: fakeredis.FakeAsyncRedis(server=server)
    )
    result = await agent.explain(TRANSACTION, 0.75)
    assert result.backend == "fallback" and "R001" in result.rules_used
