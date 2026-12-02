"""Общий порядок фич и интерфейс вероятностного скоринга."""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATASET_PATH: Path = PROJECT_ROOT / "data" / "dataset.csv"
MODEL_NAME: str = "fraud-lightgbm"
FEATURE_NAMES: tuple[str, ...] = (
    "amount",
    "tx_count_1h",
    "tx_sum_1h",
    "tx_sum_24h",
    "tx_count_24h",
    "avg_amount_7d",
    "is_new_merchant",
    "hour_of_day",
    "day_of_week",
)


class ProbabilityModel(Protocol):
    def predict_proba(self, rows: list[list[float]]) -> Sequence[Sequence[float]]: ...


def positive_probabilities(model: ProbabilityModel, rows: list[list[float]]) -> list[float]:
    probabilities: Sequence[Sequence[float]] = model.predict_proba(rows)
    if len(probabilities) != len(rows):
        raise ValueError("Модель вернула неверное число предсказаний")
    scores: list[float] = []
    pair: Sequence[float]
    for pair in probabilities:
        if len(pair) != 2:
            raise ValueError("Ожидаются вероятности двух классов [0, 1]")
        score: float = float(pair[1])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Модель вернула невалидную вероятность")
        scores.append(score)
    return scores
