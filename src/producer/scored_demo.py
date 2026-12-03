"""Конечный демо-поток: исходные транзакции + реальные оценки API в Kafka.

Это демонстрация интеграции, а не потоковый расчёт rolling-фичей: у каждого
синтетического пользователя нет истории, агрегаты равны нулю.
"""

import argparse
import asyncio
import logging
import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
from aiokafka import AIOKafkaProducer
from dotenv import load_dotenv

from src.models.scored_transaction import ScoredTransaction
from src.models.transaction import Transaction
from src.producer.generator import serialize_value


def demo_transaction(index: int, now: datetime) -> Transaction:
    return Transaction(
        user_id=f"demo_{uuid4().hex}",
        merchant_id=f"merchant_demo_{index % 13:02d}",
        amount=49000.0 if index % 3 == 0 else 1000.0,
        # Backdate synthetic events to populate the 15-minute analytical window.
        timestamp=now - timedelta(minutes=index % 12),
        is_fraud=index % 3 == 0,
    )


def demo_features(transaction: Transaction) -> dict[str, float | int]:
    return {
        "amount": transaction.amount,
        "tx_count_1h": 0,
        "tx_sum_1h": 0.0,
        "tx_sum_24h": 0.0,
        "tx_count_24h": 0,
        "avg_amount_7d": 0.0,
        "is_new_merchant": 1,
        "hour_of_day": transaction.timestamp.hour,
        "day_of_week": transaction.timestamp.isoweekday() % 7,
    }


async def publish_demo(count: int, interval: float) -> None:
    logger = logging.getLogger(__name__)
    producer = AIOKafkaProducer(
        bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092"),
        value_serializer=serialize_value,
        acks="all",
        enable_idempotence=True,
    )
    raw_topic: str = os.getenv("KAFKA_TOPIC", "transactions")
    scored_topic: str = os.getenv("KAFKA_SCORED_TOPIC", "scored-transactions")
    api_url: str = os.getenv("SCORING_API_URL", "http://localhost:8000")
    duplicates: int = 0
    alerts: int = 0
    try:
        await producer.start()
        async with httpx.AsyncClient(base_url=api_url, timeout=15.0) as client:
            for index in range(count):
                transaction: Transaction = demo_transaction(index, datetime.now(UTC))
                response: httpx.Response = await client.post(
                    "/score", json=demo_features(transaction)
                )
                response.raise_for_status()
                scored: ScoredTransaction = ScoredTransaction.model_validate(
                    {**transaction.model_dump(), **response.json()}
                )
                key: bytes = str(transaction.event_id).encode("ascii")
                await producer.send_and_wait(
                    raw_topic, transaction.model_dump(mode="json"), key=key
                )
                value: dict[str, object] = scored.model_dump(mode="json")
                await producer.send_and_wait(scored_topic, value, key=key)
                alerts += int(scored.is_fraud_predicted)
                # Deliberate at-least-once redelivery with identical id/version/body.
                if index % 10 == 0:
                    await producer.send_and_wait(scored_topic, value, key=key)
                    duplicates += 1
                await asyncio.sleep(interval)
    finally:
        await producer.stop()
    logger.info(
        "Опубликовано: %d транзакций, %d оценок API, %d повторов; фрод-срабатываний: %d",
        count,
        count,
        duplicates,
        alerts,
    )


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--interval", type=float, default=0.05)
    args = parser.parse_args()
    if args.count < 1 or args.interval < 0:
        parser.error("--count должен быть > 0, --interval должен быть >= 0")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(publish_demo(args.count, args.interval))


if __name__ == "__main__":
    main()
