"""Асинхронный генератор транзакций для Kafka."""

import asyncio
import json
import logging
import os
import random
from datetime import UTC, datetime

from aiokafka import AIOKafkaProducer
from dotenv import load_dotenv
from faker import Faker

from src.models.transaction import Transaction

FRAUD_MERCHANTS: set[str] = {"merchant_casino_", "merchant_crypto_"}


def serialize_value(value: dict[str, object]) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def generate_transaction(fake: Faker, forced_hour_int: int | None = None) -> Transaction:
    timestamp: datetime = datetime.now(UTC)
    user_id: str = f"user_{random.randint(1, 1000)}"
    merchant_roll: float = random.random()
    merchant_id: str
    if merchant_roll < 0.01:
        merchant_id = f"merchant_casino_{fake.random_int(1, 100)}"
    elif merchant_roll < 0.02:
        merchant_id = f"merchant_crypto_{fake.random_int(1, 100)}"
    else:
        merchant_id = fake.bothify(text="merchant_????_###")
    amount: float = round(random.uniform(10, 50000), 2)
    hour_of_day: int = (
        forced_hour_int if forced_hour_int is not None else datetime.now(UTC).hour
    )

    # is_new_merchant почти всегда равен 1 при случайных merchant и не даёт полезного сигнала.
    # Час UTC даёт сигнал для ночных транзакций; используем время самого события.
    # amount > 30000 × 0.15: усиливает сигнал по сумме, чтобы модель выучила amount как фичу.
    is_fraud: bool = (
        any(merchant in merchant_id for merchant in FRAUD_MERCHANTS)
        or (amount > 30000 and random.random() < 0.15)
        or (hour_of_day in (2, 3, 4, 5) and amount > 30000 and random.random() < 0.1)
    )
    return Transaction(
        user_id=user_id,
        merchant_id=merchant_id,
        amount=amount,
        timestamp=timestamp,
        is_fraud=is_fraud,
    )


async def main() -> None:
    load_dotenv()
    forced_hour: str | None = os.getenv("FORCE_HOUR")
    forced_hour_int: int | None = int(forced_hour) if forced_hour else None
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fake: Faker = Faker()
    topic: str = os.getenv("KAFKA_TOPIC", "transactions")
    producer: AIOKafkaProducer = AIOKafkaProducer(
        bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092"),
        value_serializer=serialize_value,
        acks="all",
    )

    try:
        await producer.start()
        while True:
            transaction: Transaction = generate_transaction(fake, forced_hour_int)
            await producer.send_and_wait(topic, transaction.model_dump(mode="json"))
            await asyncio.sleep(random.uniform(0.05, 0.3))
    finally:
        await producer.stop()


if __name__ == "__main__":
    asyncio.run(main())
