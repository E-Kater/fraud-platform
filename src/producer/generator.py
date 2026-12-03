"""Асинхронный генератор транзакций для Kafka."""

import argparse
import asyncio
import json
import logging
import math
import os
import random
from datetime import UTC, datetime
from pathlib import Path

from aiokafka import AIOKafkaProducer
from dotenv import load_dotenv
from faker import Faker

from src.datasets.sparkov import TRAIN_PATH, iter_transactions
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
    hour_of_day: int = forced_hour_int if forced_hour_int is not None else datetime.now(UTC).hour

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


async def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("synthetic", "sparkov"), default="synthetic")
    parser.add_argument("--dataset-path", type=Path, default=TRAIN_PATH)
    parser.add_argument(
        "--limit",
        type=int,
        help="Конечное число событий; без флага — весь CSV/бесконечная синтетика",
    )
    parser.add_argument("--interval", type=float, help="Задержка между событиями в секундах")
    parser.add_argument("--topic", help="Kafka topic; по умолчанию Sparkov изолирован от синтетики")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть >= 1")
    if args.interval is not None and (not math.isfinite(args.interval) or args.interval < 0):
        parser.error("--interval должен быть конечным числом >= 0")
    if args.source == "sparkov" and not args.dataset_path.is_file():
        parser.error("Sparkov CSV не найден. Запустите python -m src.datasets.download")
    forced_hour: str | None = os.getenv("FORCE_HOUR")
    forced_hour_int: int | None = (
        int(forced_hour) if forced_hour and args.source == "synthetic" else None
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fake: Faker = Faker()
    topic: str = args.topic or (
        os.getenv("KAFKA_DATASET_TOPIC", "transactions-sparkov")
        if args.source == "sparkov"
        else os.getenv("KAFKA_TOPIC", "transactions")
    )
    producer: AIOKafkaProducer = AIOKafkaProducer(
        bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092"),
        value_serializer=serialize_value,
        acks="all",
    )

    try:
        await producer.start()
        published = 0
        source = (
            iter_transactions(args.dataset_path, args.limit) if args.source == "sparkov" else None
        )
        while args.limit is None or published < args.limit:
            if source is None:
                transaction = generate_transaction(fake, forced_hour_int)
            else:
                candidate = next(source, None)
                if candidate is None:
                    break
                transaction = candidate
            await producer.send_and_wait(
                topic,
                transaction.model_dump(mode="json"),
                key=transaction.user_id.encode() if source is not None else None,
            )
            published += 1
            delay = (
                args.interval
                if args.interval is not None
                else (random.uniform(0.05, 0.3) if source is None else 0.0)
            )
            if delay:
                await asyncio.sleep(delay)
        logging.getLogger(__name__).info(
            "Опубликовано %d событий | source=%s | topic=%s", published, args.source, topic
        )
    finally:
        await producer.stop()


if __name__ == "__main__":
    asyncio.run(main())
