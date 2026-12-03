"""Сортировка полного CSV на диске: исходный Sparkov не везде хронологичен."""

import csv
import math
import sqlite3
from datetime import datetime
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

FIELDS = ("trans_date_trans_time", "cc_num", "merchant", "amt", "trans_num", "is_fraud")


def prepare_replay(source_path: Path, output_path: Path) -> dict[str, object]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sort-", dir=output_path.parent) as temporary:
        root = Path(temporary)
        connection = sqlite3.connect(root / "events.sqlite")
        try:
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA cache_size=-32768")
            connection.execute(
                "CREATE TABLE events (ts TEXT, card TEXT, merchant TEXT, amount TEXT, "
                "id TEXT PRIMARY KEY, fraud INTEGER)"
            )
            count = fraud = 0
            previous: str | None = None
            monotonic = True
            with source_path.open(encoding="utf-8-sig", newline="") as source:
                reader: csv.DictReader[str] = csv.DictReader(source)
                if set(FIELDS) - set(reader.fieldnames or []):
                    raise ValueError("В исходном CSV отсутствуют поля Sparkov")
                while chunk := list(islice(reader, 10000)):
                    values = []
                    for row in chunk:
                        timestamp = row[FIELDS[0]]
                        datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
                        amount = float(row["amt"])
                        if (
                            not math.isfinite(amount)
                            or amount <= 0
                            or row["is_fraud"] not in ("0", "1")
                        ):
                            raise ValueError(
                                f"Неверная сумма/метка в {source_path.name}, строка {count + 2}"
                            )
                        if previous is not None and timestamp < previous:
                            monotonic = False
                        previous = timestamp
                        count += 1
                        fraud += int(row["is_fraud"])
                        values.append(tuple(row[name] for name in FIELDS))
                    connection.executemany("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)", values)
            connection.commit()
            if count == 0:
                raise ValueError("Исходный Sparkov CSV пуст")
            path = root / "sorted.csv"
            with path.open("w", encoding="utf-8", newline="") as target:
                writer = csv.writer(target, lineterminator="\n")
                writer.writerow(FIELDS)
                writer.writerows(
                    connection.execute(
                        "SELECT ts, card, merchant, amount, id, fraud FROM events ORDER BY ts, id"
                    )
                )
            bounds = connection.execute(
                "SELECT min(ts), max(ts), count(DISTINCT card) FROM events"
            ).fetchone()
            path.replace(output_path)
            return {
                "rows": count,
                "fraud": fraud,
                "fraud_rate": fraud / count,
                "first_timestamp": bounds[0],
                "last_timestamp": bounds[1],
                "card_ids": bounds[2],
                "source_was_chronological": monotonic,
                "sort_key": ["trans_date_trans_time", "trans_num"],
            }
        finally:
            connection.close()
