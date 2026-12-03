from datetime import UTC, datetime

import httpx
import pytest
from pydantic import ValidationError

from src.models.scored_transaction import ScoredTransaction
from src.producer.scored_demo import demo_features, demo_transaction, publish_demo


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan"), float("inf")])
def test_scored_event_rejects_invalid_probability(score: float) -> None:
    transaction = demo_transaction(0, datetime.now(UTC))
    with pytest.raises(ValidationError, match="risk_score"):
        ScoredTransaction(
            **transaction.model_dump(),
            risk_score=score,
            is_fraud_predicted=True,
            model_version="5",
        )


def test_demo_features_match_event_time_and_empty_history() -> None:
    # Sunday is 0 in the dataset, while datetime.weekday() would give 6.
    transaction = demo_transaction(1, datetime(2026, 12, 6, 0, 0, 30, tzinfo=UTC))
    features = demo_features(transaction)
    assert features["day_of_week"] == 6  # backdated one minute into Saturday
    assert features["hour_of_day"] == 23
    assert features["amount"] == transaction.amount
    assert features["tx_count_1h"] == features["tx_sum_24h"] == 0


@pytest.mark.asyncio
async def test_unavailable_scoring_publishes_no_events(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from src.producer import scored_demo

    producer = MagicMock(start=AsyncMock(), stop=AsyncMock(), send_and_wait=AsyncMock())
    monkeypatch.setattr(scored_demo, "AIOKafkaProducer", MagicMock(return_value=producer))

    async def unavailable(*args: object, **kwargs: object) -> httpx.Response:
        return httpx.Response(503, request=httpx.Request("POST", "http://api/score"))

    monkeypatch.setattr(httpx.AsyncClient, "post", unavailable)
    with pytest.raises(httpx.HTTPStatusError):
        await publish_demo(1, 0)
    producer.send_and_wait.assert_not_called()
    producer.stop.assert_awaited_once()
