"""Создание отдельной Postgres БД и Kafka-топика для Sparkov без очистки текущих данных."""

import argparse
import asyncio
import os
import re

import asyncpg  # type: ignore[import-untyped]
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import TopicAlreadyExistsError
from dotenv import load_dotenv
from sqlalchemy.engine import make_url

from src.ml.common import PROJECT_ROOT


async def setup(database: str = "fraud_sparkov", topic: str = "transactions-sparkov") -> str:
    if not re.fullmatch(r"fraud_sparkov(?:_[a-z0-9]+)?", database):
        raise ValueError("Имя БД должно быть fraud_sparkov или fraud_sparkov_<суффикс>")
    if not re.fullmatch(r"transactions-sparkov(?:-[a-z0-9]+)?", topic):
        raise ValueError("Нужен отдельный топик transactions-sparkov[-суффикс]")
    url = make_url(
        os.getenv("DATABASE_URL", "postgresql+asyncpg://fraud:fraud@localhost:5432/fraud_db")
    )
    admin = await asyncpg.connect(
        url.set(drivername="postgresql", database="postgres").render_as_string(hide_password=False)
    )
    try:
        exists = await admin.fetchval("SELECT 1 FROM pg_database WHERE datname=$1", database)
        if not exists:
            await admin.execute(f'CREATE DATABASE "{database}"')
    finally:
        await admin.close()
    target = url.set(database=database)
    connection = await asyncpg.connect(
        target.set(drivername="postgresql").render_as_string(hide_password=False)
    )
    try:
        if await connection.fetchval("SELECT to_regclass('public.transactions')") is None:
            await connection.execute((PROJECT_ROOT / "sql" / "init.sql").read_text())
    finally:
        await connection.close()
    kafka = AIOKafkaAdminClient(
        bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092")
    )
    try:
        await kafka.start()
        try:
            await kafka.create_topics(
                [NewTopic(name=topic, num_partitions=1, replication_factor=1)]
            )
        except TopicAlreadyExistsError:
            pass
    finally:
        await kafka.close()
    return database


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default="fraud_sparkov")
    parser.add_argument("--topic", default="transactions-sparkov")
    args = parser.parse_args()
    print(f"Готово: database={asyncio.run(setup(args.database, args.topic))}, topic={args.topic}")


if __name__ == "__main__":
    main()
