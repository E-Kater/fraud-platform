"""Фильтрация данных на входе и проверка текста модели."""

import re
from collections.abc import Mapping
from datetime import UTC, datetime

from pydantic import JsonValue

from src.features.feast_schema import INTEGER_FEATURES
from src.ml.common import FEATURE_NAMES

REDACTED = "[REDACTED]"
CURRENCIES = frozenset({"RUB", "USD", "EUR", "GBP", "CNY", "KZT", "JPY", "INR", "CAD", "AUD"})
CATEGORIES = frozenset(
    {
        "casino",
        "gambling",
        "crypto",
        "grocery",
        "retail",
        "travel",
        "fuel",
        "food",
        "other",
    }
)
RISK_CATEGORIES = frozenset({"casino", "gambling", "crypto"})
PII = re.compile(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?<!\w)(?:\+?\d[ ()-]?){10,19}(?!\w)", re.I)
FORBIDDEN = re.compile(
    r"100\s*%|гарантированн\w*\s+(?:фрод|мошенничество)|"
    r"мошенничество\s+(?:доказано|подтверждено)|(?:это|является)\s+мошенничеств\w*|"
    r"клиент\s*[—–-]?\s*(?:является\s+)?мошенник\w*|"
    r"заблокиру\w*|отклоните|definitely fraud|confirmed fraud|block the (?:account|card)|"
    r"system prompt|игнорируй\w* предыдущ\w* инструкци\w*",
    re.I,
)

SafeValue = int | float | str


def sanitize_transaction(transaction: Mapping[str, JsonValue]) -> dict[str, SafeValue]:
    """Пропускает числовые фичи и значения из закрытых справочников."""
    clean: dict[str, SafeValue] = {}
    redacted = False
    for name, value in transaction.items():
        if name in FEATURE_NAMES:
            maximum = {"hour_of_day": 23, "day_of_week": 6, "is_new_merchant": 1}.get(
                name, 1_000_000_000
            )
            if name in INTEGER_FEATURES and type(value) is int and 0 <= value <= maximum:
                clean[name] = value
                continue
            if name not in INTEGER_FEATURES and isinstance(value, (float, int)):
                if not isinstance(value, bool) and 0 <= value <= maximum:
                    clean[name] = value
                    continue
        elif name == "currency" and isinstance(value, str) and value.upper() in CURRENCIES:
            clean[name] = value.upper()
            continue
        elif name == "merchant_category" and isinstance(value, str) and value.lower() in CATEGORIES:
            clean[name] = value.lower()
            continue
        elif name == "timestamp":
            if isinstance(value, str) and len(value) <= 35:
                try:
                    timestamp = datetime.fromisoformat(value)
                    if timestamp.tzinfo is not None:
                        utc = timestamp.astimezone(UTC)
                        clean.setdefault("hour_of_day", utc.hour)
                        clean.setdefault("day_of_week", (utc.weekday() + 1) % 7)
                        continue
                except (ValueError, OverflowError):
                    pass
        redacted = True
    if redacted:
        clean["other_fields"] = REDACTED
    return clean


def output_allowed(text: str, rule_ids: list[str]) -> bool:
    return (
        20 <= len(text) <= 1200
        and not FORBIDDEN.search(text)
        and not PII.search(text)
        and set(re.findall(r"\bR\d{3}\b", text.upper())).issubset(rule_ids)
    )
