"""Kafka → MV → ClickHouse: реальные offsets, повторы и версии событий."""

import asyncio
import json
import os
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from aiokafka import AIOKafkaProducer

from src.llm.clickhouse import fetch_user_activity
from src.models.scored_transaction import ScoredTransaction
from src.models.transaction import Transaction
from src.producer.generator import serialize_value

pytestmark = pytest.mark.docker


@pytest.mark.parametrize("name", ["top_merchants", "risk_quantile", "count_per_minute"])
def test_analytics_queries_execute(clickhouse_client: httpx.Client, name: str) -> None:
    sql = (Path(__file__).resolve().parents[1] / "sql" / "clickhouse" / f"{name}.sql").read_text(
        encoding="utf-8"
    )
    rows = query(clickhouse_client, sql.strip().removesuffix(";"))
    if name == "top_merchants":
        assert len(rows) <= 10
        assert all(int(str(row["fraud_alerts"])) > 0 for row in rows)
    elif name == "risk_quantile":
        assert len(rows) == 1
        assert int(str(rows[0]["scored_events"])) >= 0
        score = rows[0]["risk_score_p99"]
        assert score is None or 0 <= float(str(score)) <= 1
    else:
        assert len(rows) == 16
        assert all(row["transactions"] >= row["scored"] >= row["fraud_alerts"] for row in rows)


@pytest.fixture(scope="module")
def clickhouse_client() -> Iterator[httpx.Client]:
    with httpx.Client(
        base_url=os.getenv("CLICKHOUSE_URL", "http://localhost:8123"),
        auth=(os.getenv("CLICKHOUSE_USER", "fraud"), os.getenv("CLICKHOUSE_PASSWORD", "fraud")),
        timeout=10.0,
    ) as client:
        try:
            response = client.post("/", content="SELECT 1 FROM fraud.transactions LIMIT 0")
        except httpx.HTTPError:
            pytest.skip("ClickHouse not running: docker compose --profile analytics up -d")
        response.raise_for_status()
        yield client


def query(client: httpx.Client, sql: str) -> list[dict[str, object]]:
    response = client.post(
        "/",
        params={"output_format_json_quote_64bit_integers": "0"},
        content=f"{sql} FORMAT JSONEachRow",
    )
    response.raise_for_status()
    return [json.loads(line) for line in response.text.splitlines()]


@pytest.mark.asyncio
async def test_kafka_ingestion_versions_and_deduplication(clickhouse_client: httpx.Client) -> None:
    merchant = f"integration_{uuid4().hex}"
    raw = Transaction(
        user_id=f"integration_user_{uuid4().hex}",
        merchant_id=merchant,
        amount=1234.56,
        timestamp=datetime.now(UTC),
    )
    unscored = raw.model_copy(
        update={"event_id": uuid4(), "timestamp": raw.timestamp - timedelta(seconds=1)}
    )
    scored = ScoredTransaction(
        **raw.model_dump(),
        risk_score=0.25,
        is_fraud_predicted=False,
        model_version="test-v1",
    )
    corrected = scored.model_copy(
        update={"event_version": 2, "risk_score": 0.9, "is_fraud_predicted": True}
    )
    producer = AIOKafkaProducer(
        bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092"),
        value_serializer=serialize_value,
        acks="all",
    )
    try:
        await producer.start()
        # Send higher version first, then stale versions and duplicates.
        for event in (corrected, scored, corrected):
            await producer.send_and_wait(
                "scored-transactions", event.model_dump(mode="json"), key=str(raw.event_id).encode()
            )
        for event in (raw, raw, unscored):
            await producer.send_and_wait("transactions", event.model_dump(mode="json"))
    finally:
        await producer.stop()

    deadline = time.monotonic() + 40
    rows: list[dict[str, object]] = []
    while time.monotonic() < deadline:
        rows = query(
            clickhouse_client,
            "SELECT toString(event_id) AS event_id, toString(amount) AS amount, "
            "risk_score, is_fraud_predicted, model_version, event_version, "
            "toUnixTimestamp64Micro(timestamp) AS timestamp_us "
            f"FROM fraud.transactions FINAL WHERE merchant_id = '{merchant}'",
        )
        if len(rows) == 2 and any(row["event_version"] == 2 for row in rows):
            break
        await asyncio.sleep(0.5)

    by_id = {row["event_id"]: row for row in rows}
    assert len(rows) == 2, rows
    result = by_id[str(raw.event_id)]
    assert result["risk_score"] == 0.9
    assert result["is_fraud_predicted"] is True
    assert result["model_version"] == "test-v1"
    assert result["event_version"] == 2
    assert result["amount"] == "1234.56"
    assert int(str(result["timestamp_us"])) == int(raw.timestamp.timestamp() * 1_000_000)
    assert by_id[str(unscored.event_id)]["risk_score"] is None
    aggregates = query(
        clickhouse_client,
        "SELECT count() AS events, countIf(is_fraud_predicted) AS alerts, "
        "quantile(0.99)(risk_score) AS p99 FROM fraud.transactions FINAL "
        f"WHERE merchant_id = '{merchant}'",
    )[0]
    assert aggregates == {"events": 2, "alerts": 1, "p99": 0.9}
    activity = await fetch_user_activity(raw.user_id)
    assert activity is not None
    assert activity.risk_score == 0.9
    assert activity.is_fraud_predicted is True
    assert activity.tx_count_1h == activity.tx_count_24h == 2


@pytest.mark.asyncio
async def test_malformed_message_goes_to_dead_letter_queue(clickhouse_client: httpx.Client) -> None:
    marker = f"invalid_clickhouse_{uuid4().hex}"
    producer = AIOKafkaProducer(
        bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092"),
        acks="all",
    )
    try:
        await producer.start()
        await producer.send_and_wait("scored-transactions", marker.encode())
    finally:
        await producer.stop()
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        # System log tables are created lazily when the first buffer is flushed.
        if query(clickhouse_client, "EXISTS TABLE system.dead_letter_queue")[0]["result"] == 0:
            await asyncio.sleep(0.5)
            continue
        rows = query(
            clickhouse_client,
            "SELECT raw_message, error FROM system.dead_letter_queue "
            f"WHERE raw_message = '{marker}'",
        )
        if rows:
            assert rows[0]["error"]
            return
        await asyncio.sleep(0.5)
    pytest.fail(f"Malformed Kafka message was not captured: {marker}")
