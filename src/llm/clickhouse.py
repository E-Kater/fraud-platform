"""Признаки пользователя из журнала транзакций ClickHouse."""

import os

import httpx
from pydantic import BaseModel, Field, JsonValue

USER_ACTIVITY_SQL = """
SELECT
    toFloat64(amount) AS latest_amount,
    currency,
    toHour(timestamp) AS hour_of_day,
    toDayOfWeek(timestamp) % 7 AS day_of_week,
    risk_score,
    is_fraud_predicted,
    count() OVER last_hour AS tx_count_1h,
    count() OVER last_day AS tx_count_24h,
    toFloat64(sumIf(amount, currency = 'RUB') OVER last_hour) AS tx_sum_1h,
    toFloat64(sumIf(amount, currency = 'RUB') OVER last_day) AS tx_sum_24h
FROM fraud.transactions FINAL
WHERE user_id = {user_id:String}
WINDOW
    last_hour AS (
        ORDER BY toUnixTimestamp64Milli(timestamp)
        RANGE BETWEEN 3600000 PRECEDING AND CURRENT ROW
    ),
    last_day AS (
        ORDER BY toUnixTimestamp64Milli(timestamp)
        RANGE BETWEEN 86400000 PRECEDING AND CURRENT ROW
    )
ORDER BY timestamp DESC, event_id DESC
LIMIT 1
SETTINGS readonly = 1, max_execution_time = 3, output_format_json_quote_64bit_integers = 0
FORMAT JSONEachRow
"""


class UserActivity(BaseModel):
    latest_amount: float
    currency: str
    hour_of_day: int
    day_of_week: int
    risk_score: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    is_fraud_predicted: bool | None
    tx_count_1h: int
    tx_count_24h: int
    tx_sum_1h: float
    tx_sum_24h: float

    def rule_features(self) -> dict[str, JsonValue]:
        features: dict[str, JsonValue] = {
            "amount": self.latest_amount,
            "currency": self.currency,
            "hour_of_day": self.hour_of_day,
            "day_of_week": self.day_of_week,
            "tx_count_1h": self.tx_count_1h,
            "tx_count_24h": self.tx_count_24h,
        }
        if self.currency == "RUB":
            features.update(tx_sum_1h=self.tx_sum_1h, tx_sum_24h=self.tx_sum_24h)
        return features


async def fetch_user_activity(user_id: str) -> UserActivity | None:
    async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
        response = await client.post(
            os.getenv("CLICKHOUSE_URL", "http://localhost:8123"),
            auth=(
                os.getenv("CLICKHOUSE_USER", "fraud"),
                os.getenv("CLICKHOUSE_PASSWORD", "fraud"),
            ),
            params={"param_user_id": user_id, "wait_end_of_query": "1"},
            content=USER_ACTIVITY_SQL,
        )
        response.raise_for_status()
    body = response.content.strip()
    return UserActivity.model_validate_json(body) if body else None
