import csv
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.datasets.prepare import prepare_replay
from src.datasets.setup import setup
from src.datasets.sparkov import REQUIRED_COLUMNS, adapt_row, iter_transactions
from src.models.transaction import Transaction
from src.producer import generator


@pytest.fixture
def raw_row() -> dict[str, str]:
    return {
        "trans_date_trans_time": "2019-01-01 01:02:03",
        "cc_num": "1234567890123456789",
        "merchant": "fraud_casino_test",
        "amt": "1234.56",
        "trans_num": "4e602c8808d5bb281f3766e2fc9e6880",
        "is_fraud": "0",
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=sorted(REQUIRED_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def test_mapping_preserves_label_time_currency_and_stable_ids(raw_row: dict[str, str]) -> None:
    event = adapt_row(raw_row)
    assert event == adapt_row(dict(raw_row))
    assert event.timestamp == datetime(2019, 1, 1, 1, 2, 3, tzinfo=UTC)
    assert event.is_fraud is False  # merchant name must not invoke synthetic heuristics
    assert event.currency == "USD"
    assert event.amount == 1234.56
    assert event.user_id.startswith("sparkov:")
    assert raw_row["cc_num"] not in event.user_id
    other = adapt_row({**raw_row, "trans_num": "second", "is_fraud": "1"})
    assert other.event_id != event.event_id
    assert other.user_id == event.user_id
    assert other.is_fraud is True
    assert Transaction.model_validate(event.model_dump(mode="json")) == event


@pytest.mark.parametrize("amount", ["0", "-1", "NaN", "inf"])
def test_bad_amount_is_not_published(raw_row: dict[str, str], amount: str) -> None:
    with pytest.raises(ValueError):
        adapt_row({**raw_row, "amt": amount})


def test_reader_rejects_bad_label_and_missing_cells(
    tmp_path: Path, raw_row: dict[str, str]
) -> None:
    path = tmp_path / "source.csv"
    write_csv(path, [{**raw_row, "is_fraud": "2"}])
    with pytest.raises(ValueError, match="строка Sparkov CSV 2"):
        list(iter_transactions(path))
    write_csv(path, [{**raw_row, "cc_num": ""}])
    with pytest.raises(ValueError, match="обязательные поля"):
        list(iter_transactions(path))


def test_reader_limit_and_chronological_order(tmp_path: Path, raw_row: dict[str, str]) -> None:
    path = tmp_path / "source.csv"
    write_csv(path, [raw_row, {**raw_row, "trans_date_trans_time": "2018-12-31 23:59:59"}])
    assert len(list(iter_transactions(path, limit=1))) == 1
    with pytest.raises(ValueError, match="отсортирован"):
        list(iter_transactions(path))


def test_reader_requires_schema(tmp_path: Path) -> None:
    path = tmp_path / "source.csv"
    path.write_text("amt,is_fraud\n1,0\n")
    with pytest.raises(ValueError, match="отсутствуют колонки"):
        list(iter_transactions(path))


@pytest.mark.asyncio
async def test_dataset_generator_is_finite_isolated_and_ignores_force_hour(
    tmp_path: Path, raw_row: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "source.csv"
    write_csv(path, [raw_row, {**raw_row, "trans_num": "second", "is_fraud": "1"}])
    producer = MagicMock(start=AsyncMock(), stop=AsyncMock(), send_and_wait=AsyncMock())
    monkeypatch.setattr(generator, "AIOKafkaProducer", MagicMock(return_value=producer))
    monkeypatch.setattr(generator, "load_dotenv", lambda: None)
    monkeypatch.setenv("FORCE_HOUR", "not-used-for-dataset")
    monkeypatch.setenv("KAFKA_TOPIC", "existing-synthetic-topic")
    monkeypatch.delenv("KAFKA_DATASET_TOPIC", raising=False)
    await generator.main(["--source", "sparkov", "--dataset-path", str(path), "--limit", "20"])
    assert producer.send_and_wait.await_count == 2
    first = producer.send_and_wait.call_args_list[0]
    assert first.args[0] == "transactions-sparkov"
    assert first.args[1] == adapt_row(raw_row).model_dump(mode="json")
    assert first.kwargs["key"] == adapt_row(raw_row).user_id.encode()
    producer.stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_default_generator_keeps_synthetic_topic(monkeypatch: pytest.MonkeyPatch) -> None:
    producer = MagicMock(start=AsyncMock(), stop=AsyncMock(), send_and_wait=AsyncMock())
    monkeypatch.setattr(generator, "AIOKafkaProducer", MagicMock(return_value=producer))
    monkeypatch.setattr(generator, "load_dotenv", lambda: None)
    monkeypatch.setenv("KAFKA_TOPIC", "existing-synthetic-topic")
    monkeypatch.setenv("FORCE_HOUR", "3")
    await generator.main(["--limit", "2", "--interval", "0"])
    assert producer.send_and_wait.await_count == 2
    assert producer.send_and_wait.call_args.args[0] == "existing-synthetic-topic"
    event = Transaction.model_validate(producer.send_and_wait.call_args.args[1])
    assert event.currency == "RUB"
    assert not event.user_id.startswith("sparkov:")


@pytest.mark.asyncio
async def test_setup_refuses_operational_database() -> None:
    with pytest.raises(ValueError, match="Имя БД"):
        await setup("fraud_db")


def test_prepare_sorts_complete_history_without_changing_labels(
    tmp_path: Path, raw_row: dict[str, str]
) -> None:
    source = tmp_path / "raw.csv"
    output = tmp_path / "ordered.csv"
    early = {
        **raw_row,
        "trans_date_trans_time": "2018-12-31 23:59:59",
        "trans_num": "early",
        "is_fraud": "1",
    }
    write_csv(source, [raw_row, early])
    stats = prepare_replay(source, output)
    events = list(iter_transactions(output))
    assert events == [adapt_row(early), adapt_row(raw_row)]
    assert stats["source_was_chronological"] is False
    assert stats["rows"] == 2
    assert stats["fraud"] == 1


def test_empty_prepare_preserves_previous_file(tmp_path: Path) -> None:
    source = tmp_path / "raw.csv"
    output = tmp_path / "ordered.csv"
    write_csv(source, [])
    output.write_text("previous data")
    with pytest.raises(ValueError, match="пуст"):
        prepare_replay(source, output)
    assert output.read_text() == "previous data"
