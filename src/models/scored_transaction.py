"""Оценённая транзакция для отдельного Kafka-топика аналитики."""

from pydantic import Field

from src.models.transaction import Transaction


class ScoredTransaction(Transaction):
    risk_score: float = Field(ge=0, le=1)
    is_fraud_predicted: bool
    model_version: str = Field(min_length=1)
    # 0 зарезервирован для исходного события; при перескоринге версия должна расти.
    event_version: int = Field(default=1, ge=1, le=2**64 - 1)
