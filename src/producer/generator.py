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


FRAUD_MERCHANTS = {"merchant_casino_", "merchant_crypto_"}


def serialize_value(value: dict[str, object]) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


async def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fake = Faker()
    topic = os.getenv("KAFKA_TOPIC", "transactions")
    producer = AIOKafkaProducer(
        bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092"),
        value_serializer=serialize_value,
        acks="all",
    )

    def generate_transaction() -> Transaction:
        # Явно генерируем "плохие" merchant_id, чтобы эвристика is_fraud срабатывала не только по amount.
        merchant_roll = random.random()
        if merchant_roll < 0.04:
            merchant_id = f"merchant_casino_{fake.random_int(1, 100)}"
        elif merchant_roll < 0.08:
            merchant_id = f"merchant_crypto_{fake.random_int(1, 100)}"
        else:
            merchant_id = fake.bothify(text="merchant_????_###")
        amount = round(random.uniform(10, 50000), 2)
        return Transaction(
            user_id=f"user_{random.randint(1, 1000)}",
            merchant_id=merchant_id,
            amount=amount,
            timestamp=datetime.now(UTC),
            is_fraud=(
                any(m in merchant_id for m in FRAUD_MERCHANTS)
                or (amount > 30000 and random.random() < 0.3)
            ),
        )

    try:
        await producer.start()
        while True:
            transaction = generate_transaction()
            await producer.send_and_wait(topic, transaction.model_dump(mode="json"))
            await asyncio.sleep(random.uniform(0.05, 0.3))
    finally:
        await producer.stop()


if __name__ == "__main__":
    asyncio.run(main())
