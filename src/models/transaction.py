"""Схема транзакции для Kafka и Postgres."""

from datetime import datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Transaction(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    event_id: UUID = Field(default_factory=uuid4)
    user_id: str
    merchant_id: str
    amount: float = Field(gt=0)
    currency: str = Field(default="RUB", max_length=3)
    timestamp: datetime
    is_fraud: bool = False

    # JSON передаёт UUID и datetime строками; остальные поля остаются строгими.
    @field_validator("event_id", mode="before")
    @classmethod
    def parse_event_id(cls, value: object) -> object:
        if isinstance(value, str):
            return UUID(value)
        return value

    @field_validator("timestamp", mode="before")
    @classmethod
    def parse_timestamp(cls, value: object) -> object:
        if isinstance(value, str):
            return datetime.fromisoformat(value)
        return value
