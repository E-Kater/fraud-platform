"""Выгрузка транзакций и исторических фич в CSV."""

import argparse
import asyncio
import csv
import logging
import math
import os
import re
from collections.abc import AsyncIterable, AsyncIterator, Mapping
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

from dotenv import load_dotenv
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncResult, create_async_engine

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
SQL_PATH: Path = PROJECT_ROOT / "sql" / "features.sql"
OUTPUT_PATH: Path = PROJECT_ROOT / "data" / "dataset.csv"
DATASET_COLUMNS: tuple[str, ...] = (
    "event_id",
    "user_id",
    "merchant_id",
    "amount",
    "timestamp",
    "is_fraud",
    "tx_count_1h",
    "tx_sum_1h",
    "tx_sum_24h",
    "tx_count_24h",
    "avg_amount_7d",
    "is_new_merchant",
    "hour_of_day",
    "day_of_week",
)
FEATURE_COLUMNS: tuple[str, ...] = ("amount", *DATASET_COLUMNS[6:])


def get_named_query(sql_source: str, name: str) -> str:
    pattern: str = rf"^-- name: {re.escape(name)}[^\S\n]*\n(.*?)(?=^-- name: |\Z)"
    match: re.Match[str] | None = re.search(pattern, sql_source, flags=re.MULTILINE | re.DOTALL)
    if match is None or not match.group(1).strip():
        raise ValueError(f"SQL-запрос {name!r} не найден или пуст")
    return match.group(1).strip()


def is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, Decimal):
        return not value.is_finite()
    return False


def prepare_csv_row(row: Mapping[str, object]) -> dict[str, object]:
    record: dict[str, object] = {column: row[column] for column in DATASET_COLUMNS}
    timestamp: object = record["timestamp"]
    label: object = record["is_fraud"]
    if not isinstance(timestamp, datetime):
        raise ValueError("В timestamp ожидается datetime из Postgres")
    if not isinstance(label, bool):
        raise ValueError("В is_fraud ожидается bool из Postgres")
    record["timestamp"] = timestamp.isoformat()
    record["is_fraud"] = int(label)
    return record


async def write_dataset(rows: AsyncIterable[Mapping[str, object]], output_path: Path) -> None:
    logger: logging.Logger = logging.getLogger(__name__)
    row_count: int = 0
    fraud_count: int = 0
    missing_counts: dict[str, int] = dict.fromkeys(FEATURE_COLUMNS, 0)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_directory: str
    # Старый CSV сохраняется, если выгрузка прервётся или данные окажутся невалидными.
    with TemporaryDirectory(dir=output_path.parent, prefix=".dataset-") as temporary_directory:
        temporary_path: Path = Path(temporary_directory) / "dataset.csv"
        csv_file: TextIO
        with temporary_path.open("w", encoding="utf-8", newline="") as csv_file:
            writer: csv.DictWriter[str] = csv.DictWriter(csv_file, fieldnames=DATASET_COLUMNS)
            writer.writeheader()
            row: Mapping[str, object]
            column: str
            async for row in rows:
                record: dict[str, object] = prepare_csv_row(row)
                for column in FEATURE_COLUMNS:
                    missing_counts[column] += int(is_missing(row[column]))
                writer.writerow(record)
                row_count += 1
                fraud_count += int(record["is_fraud"] == 1)

        fraud_rate: float = fraud_count / row_count if row_count else 0.0
        missing_total: int = sum(missing_counts.values())
        logger.info(
            "Строк: %d | fraud-строк: %d | fraud_rate: %.4f",
            row_count,
            fraud_count,
            fraud_rate,
        )
        logger.info("NaN/NULL/Inf в фичах: %d | по колонкам: %s", missing_total, missing_counts)
        if row_count == 0:
            raise ValueError("Таблица transactions пуста: сначала запустите producer и consumer")
        if missing_total:
            raise ValueError(
                "В фичах есть NaN/NULL/Inf; CSV не обновлён, проверьте исходные данные"
            )
        temporary_path.replace(output_path)
        logger.info("Датасет сохранён: %s", output_path)


async def build_dataset(output_path: Path = OUTPUT_PATH) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    query: str = get_named_query(SQL_PATH.read_text(encoding="utf-8"), "build_dataset")
    database_url: str = os.getenv(
        "DATABASE_URL", "postgresql+asyncpg://fraud:fraud@localhost:5432/fraud_db"
    )
    engine: AsyncEngine = create_async_engine(database_url, pool_pre_ping=True)
    try:
        connection: AsyncConnection
        async with engine.connect() as connection:
            result: AsyncResult[tuple[object, ...]]
            async with connection.stream(text(query)) as result:
                rows: AsyncIterator[Mapping[str, object]] = (
                    {column: row[column] for column in DATASET_COLUMNS}
                    async for row in result.mappings()
                )
                await write_dataset(rows, output_path)
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger: logging.Logger = logging.getLogger(__name__)
    try:
        asyncio.run(build_dataset(args.output))
    except (OSError, SQLAlchemyError, ValueError) as exc:
        logger.error("Не удалось собрать датасет: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
