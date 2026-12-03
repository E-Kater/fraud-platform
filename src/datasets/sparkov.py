"""Преобразование опубликованного Sparkov CSV в существующий контракт Transaction."""

import csv
import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid5

from src.ml.common import PROJECT_ROOT
from src.models.transaction import Transaction

DIRECTORY: Path = PROJECT_ROOT / "data" / "public" / "sparkov"
TRAIN_PATH: Path = DIRECTORY / "train.csv"
TEST_PATH: Path = DIRECTORY / "test.csv"
NAMESPACE: UUID = UUID("cbebdc51-488f-4d3e-83d9-eb379ee230f9")
REQUIRED_COLUMNS: set[str] = {
    "trans_date_trans_time",
    "cc_num",
    "merchant",
    "amt",
    "trans_num",
    "is_fraud",
}


def adapt_row(row: dict[str, str]) -> Transaction:
    if any(
        not isinstance(row.get(name), str) or not row[name].strip() for name in REQUIRED_COLUMNS
    ):
        raise ValueError("Пустые обязательные поля Sparkov")
    card: str = row["cc_num"].strip()
    merchant: str = row["merchant"].strip()
    transaction_id: str = row["trans_num"].strip()
    if not card.isdecimal() or not merchant or not transaction_id:
        raise ValueError("Нужны непустые cc_num, merchant и trans_num")
    if row["is_fraud"] not in ("0", "1"):
        raise ValueError("is_fraud должен быть 0 или 1")
    # Source timestamps have no timezone. We explicitly interpret their clock as UTC;
    # unix_time is not substituted because its epoch disagrees with the date column.
    timestamp = datetime.strptime(row["trans_date_trans_time"], "%Y-%m-%d %H:%M:%S").replace(
        tzinfo=UTC
    )
    return Transaction(
        event_id=uuid5(NAMESPACE, transaction_id),
        user_id="sparkov:" + hashlib.sha256(card.encode("ascii")).hexdigest(),
        merchant_id="sparkov:" + merchant,
        amount=float(row["amt"]),
        currency="USD",
        timestamp=timestamp,
        is_fraud=row["is_fraud"] == "1",
    )


def iter_transactions(path: Path = TRAIN_PATH, limit: int | None = None) -> Iterator[Transaction]:
    if limit is not None and limit < 1:
        raise ValueError("limit должен быть >= 1")
    if not path.is_file():
        raise FileNotFoundError(f"Нет {path}. Выполните python -m src.datasets.download")
    previous: datetime | None = None
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader: csv.DictReader[str] = csv.DictReader(source)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"В Sparkov CSV отсутствуют колонки: {', '.join(sorted(missing))}")
        for index, row in enumerate(reader):
            if limit is not None and index >= limit:
                break
            try:
                transaction = adapt_row(row)
                if previous is not None and transaction.timestamp < previous:
                    raise ValueError("CSV должен быть отсортирован по trans_date_trans_time")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Некорректная строка Sparkov CSV {index + 2}: {exc}") from exc
            previous = transaction.timestamp
            yield transaction
