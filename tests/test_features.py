"""Проверки экспорта без БД и план ручной проверки SQL-фич."""

import csv
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from uuid import UUID

import pytest

from src.features.build_dataset import (
    DATASET_COLUMNS,
    FEATURE_COLUMNS,
    SQL_PATH,
    get_named_query,
    is_missing,
    write_dataset,
)


def dataset_row(is_fraud: bool = False) -> dict[str, object]:
    return {
        "event_id": UUID("00000000-0000-0000-0000-000000000001"),
        "user_id": "user_1",
        "merchant_id": "merchant_test_001",
        "amount": Decimal("123.45"),
        "timestamp": datetime(2026, 12, 2, 12, 30, tzinfo=UTC),
        "is_fraud": is_fraud,
        "tx_count_1h": 0,
        "tx_sum_1h": Decimal("0"),
        "tx_sum_24h": Decimal("0"),
        "tx_count_24h": 0,
        "avg_amount_7d": Decimal("0"),
        "is_new_merchant": 1,
        "hour_of_day": 12,
        "day_of_week": 3,
    }


async def row_stream(rows: Sequence[Mapping[str, object]]) -> AsyncIterator[Mapping[str, object]]:
    for row in rows:
        yield row


def test_named_queries_are_loaded_separately() -> None:
    source: str = SQL_PATH.read_text(encoding="utf-8")
    query: str = get_named_query(source, "build_dataset")
    stats: str = get_named_query(source, "dataset_stats")

    assert query.endswith("ORDER BY tx.timestamp, tx.event_id;")
    assert "AS fraud_rate" not in query
    assert "AS fraud_rate" in stats


def test_missing_named_query_is_rejected() -> None:
    with pytest.raises(ValueError, match="не найден"):
        get_named_query("-- name: other\nSELECT 1;", "build_dataset")


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), Decimal("NaN")])
def test_non_finite_feature_is_missing(value: object) -> None:
    assert is_missing(value)


@pytest.mark.parametrize("value", [0, 0.0, Decimal("0"), 42])
def test_zero_and_finite_features_are_present(value: object) -> None:
    assert not is_missing(value)


async def test_csv_columns_labels_and_statistics(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    output: Path = tmp_path / "data" / "dataset.csv"
    caplog.set_level(logging.INFO)

    await write_dataset(row_stream([dataset_row(), dataset_row(is_fraud=True)]), output)

    with output.open(encoding="utf-8", newline="") as csv_file:
        reader: csv.DictReader[str] = csv.DictReader(csv_file)
        records: list[dict[str, str]] = list(reader)
        assert reader.fieldnames == list(DATASET_COLUMNS)
    assert [record["is_fraud"] for record in records] == ["0", "1"]
    assert records[0]["timestamp"] == "2026-12-02T12:30:00+00:00"
    assert records[0]["amount"] == "123.45"
    assert all(records[0][column] != "" for column in FEATURE_COLUMNS)
    assert "Строк: 2 | fraud-строк: 1 | fraud_rate: 0.5000" in caplog.text
    assert "NaN/NULL/Inf в фичах: 0" in caplog.text


async def test_empty_dataset_preserves_previous_csv(tmp_path: Path) -> None:
    output: Path = tmp_path / "dataset.csv"
    output.write_text("previous dataset", encoding="utf-8")

    with pytest.raises(ValueError, match="transactions пуста"):
        await write_dataset(row_stream([]), output)

    assert output.read_text(encoding="utf-8") == "previous dataset"
    assert list(tmp_path.iterdir()) == [output]


async def test_missing_feature_does_not_publish_csv(tmp_path: Path) -> None:
    output: Path = tmp_path / "dataset.csv"
    row: dict[str, object] = dataset_row()
    row["avg_amount_7d"] = None

    with pytest.raises(ValueError, match="NaN/NULL/Inf"):
        await write_dataset(row_stream([row]), output)

    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skip(reason="SQL-тесты требуют БД, проверяются вручную")
def test_sql_features_manual() -> None:
    """В Postgres проверить на небольшой истории в откатываемой транзакции:

    1. Новый merchant даёт 1, повторный с меньшим timestamp — 0.
    2. Пустая история даёт is_new_merchant=1 и все rolling-агрегаты равны 0.
    3. Текущее событие и все события с тем же timestamp не входят в историю.
    4. Строка ровно час назад входит в 1h; час и микросекунду назад — нет.
    5. Аналогичные границы для 24h и 7d; чужой user_id не влияет на фичи.
    6. Merchant из истории старше 7d всё равно считается знакомым.
    7. hour_of_day в UTC, day_of_week: воскресенье=0, суббота=6.
    """
