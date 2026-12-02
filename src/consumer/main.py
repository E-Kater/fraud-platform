"""Валидация и сохранение транзакций из Kafka."""

import asyncio
import json
import logging
import os
from decimal import Decimal
from typing import cast

from aiokafka import AIOKafkaConsumer
from dotenv import load_dotenv
from pydantic import ValidationError
from sqlalchemy import Boolean, Column, DateTime, MetaData, Numeric, Table, Text
from sqlalchemy.dialects.postgresql import UUID, insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.models.transaction import Transaction


def deserialize_value(value: bytes | None) -> object:
    if value is None:
        return None
    try:
        return cast(object, json.loads(value.decode("utf-8")))
    except (ValueError, RecursionError):
        # Ошибка десериализатора иначе прервёт получение сообщений до валидации.
        return None


def transactions_table() -> Table:
    return Table(
        "transactions",
        MetaData(),
        Column("event_id", UUID(as_uuid=True), primary_key=True),
        Column("user_id", Text, nullable=False),
        Column("merchant_id", Text, nullable=False),
        Column("amount", Numeric(12, 2), nullable=False),
        Column("currency", Text, nullable=False),
        Column("timestamp", DateTime(timezone=True), nullable=False),
        Column("is_fraud", Boolean, nullable=False),
    )


async def consume() -> None:
    load_dotenv()
    logger = logging.getLogger(__name__)
    engine = create_async_engine(
        os.getenv("DATABASE_URL", "postgresql+asyncpg://fraud:fraud@localhost:5432/fraud_db"),
        pool_pre_ping=True,
    )
    sessions = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    table = transactions_table()
    consumer = AIOKafkaConsumer(
        os.getenv("KAFKA_TOPIC", "transactions"),
        bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092"),
        group_id=os.getenv("KAFKA_GROUP_ID", "fraud-scorer-v1"),
        value_deserializer=deserialize_value,
        auto_offset_reset="earliest",
        enable_auto_commit=False,
    )

    try:
        await consumer.start()
        async for message in consumer:
            try:
                transaction = Transaction.model_validate(message.value)
            except ValidationError as exc:
                logger.warning(
                    "Skipping invalid message | topic=%s | partition=%s | offset=%s | %s",
                    message.topic,
                    message.partition,
                    message.offset,
                    exc,
                )
                await consumer.commit()
                continue

            statement = (
                insert(table)
                .values(
                    event_id=transaction.event_id,
                    user_id=transaction.user_id,
                    merchant_id=transaction.merchant_id,
                    amount=Decimal(str(transaction.amount)),
                    currency=transaction.currency,
                    timestamp=transaction.timestamp,
                    is_fraud=transaction.is_fraud,
                )
                .on_conflict_do_nothing(index_elements=["event_id"])
            )
            async with sessions() as session:
                await session.execute(statement)
                await session.commit()

            # At-least-once: offset после БД, ON CONFLICT защищает от дублей при повторе.
            await consumer.commit()
            logger.info(
                "Persisted %s | user=%s | amount=%s",
                transaction.event_id,
                transaction.user_id,
                transaction.amount,
            )
    finally:
        try:
            await consumer.stop()
        finally:
            await engine.dispose()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(consume())


if __name__ == "__main__":
    main()
