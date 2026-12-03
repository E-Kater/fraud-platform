"""Обучение baseline LightGBM и регистрация артефакта в MLflow."""

import argparse
import csv
import logging
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import mlflow
import mlflow.lightgbm
from dotenv import load_dotenv
from lightgbm import LGBMClassifier
from lightgbm.basic import LightGBMError
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.models.model import ModelInfo
from numpy import float64
from numpy.typing import NDArray
from pandas import DataFrame  # type: ignore[import-untyped]
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.ml.common import (
    DATASET_PATH,
    MODEL_NAME,
    PROJECT_ROOT,
)
from src.ml.common import FEATURE_NAMES as FEATURES


@dataclass(frozen=True)
class TemporalSplit:
    x_train: DataFrame
    x_test: DataFrame
    y_train: list[int]
    y_test: list[int]
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime


def load_dataset(path: Path = DATASET_PATH) -> tuple[DataFrame, list[int], list[datetime]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Датасет не найден: {path}. Сначала запустите features.build_dataset"
        )
    features: list[list[float]] = []
    labels: list[int] = []
    timestamps: list[datetime] = []
    with path.open(encoding="utf-8", newline="") as csv_file:
        reader: csv.DictReader[str] = csv.DictReader(csv_file)
        missing: set[str] = set((*FEATURES, "is_fraud", "timestamp")) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"В CSV отсутствуют колонки: {', '.join(sorted(missing))}")
        line_number: int
        row: dict[str, str]
        for line_number, row in enumerate(reader, start=2):
            try:
                values: list[float] = [float(row[name]) for name in FEATURES]
                label: int = int(row["is_fraud"])
                timestamp: datetime = datetime.fromisoformat(row["timestamp"])
                if timestamp.utcoffset() is None:
                    raise ValueError("timestamp должен содержать часовой пояс")
                if label not in (0, 1):
                    raise ValueError("is_fraud должен быть 0 или 1")
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("в фичах есть NaN/Inf")
                if values[0] <= 0 or any(value < 0 for value in values[1:]):
                    raise ValueError("amount должен быть > 0, остальные фичи — >= 0")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Некорректная строка CSV {line_number}: {exc}") from exc
            features.append(values)
            labels.append(label)
            timestamps.append(timestamp.astimezone(UTC))
    if not labels:
        raise ValueError("CSV не содержит транзакций")
    # Timestamp is split metadata only and must never become a model feature.
    return DataFrame(features, columns=list(FEATURES), dtype="float64"), labels, timestamps


def chronological_split(
    features: DataFrame,
    labels: list[int],
    timestamps: list[datetime],
    test_size: float = 0.2,
) -> TemporalSplit:
    """Последние ~20% событий — test; одинаковые timestamps не пересекают границу."""
    if not math.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size должен быть конечным числом в (0, 1)")
    if len(features) != len(labels) or len(labels) != len(timestamps):
        raise ValueError("Число строк, меток и timestamps должно совпадать")
    if len(labels) < 2:
        raise ValueError("Для временного сплита нужны хотя бы две транзакции")
    if any(timestamp.utcoffset() is None for timestamp in timestamps):
        raise ValueError("timestamp должен содержать часовой пояс")
    times: list[datetime] = [timestamp.astimezone(UTC) for timestamp in timestamps]
    indices: list[int] = sorted(range(len(times)), key=times.__getitem__)
    boundary: int = len(indices) - math.ceil(len(indices) * test_size)
    cutoff: datetime = times[indices[boundary]]
    while boundary > 0 and times[indices[boundary - 1]] == cutoff:
        boundary -= 1
    if boundary == 0:
        raise ValueError("Временной сплит оставил пустой train: соберите больше разных timestamps")
    train_indices: list[int] = indices[:boundary]
    test_indices: list[int] = indices[boundary:]
    y_train: list[int] = [labels[index] for index in train_indices]
    y_test: list[int] = [labels[index] for index in test_indices]
    for name, subset in (("train", y_train), ("test", y_test)):
        try:
            calculate_scale_pos_weight(subset)
        except ValueError as exc:
            raise ValueError(
                f"В {name} временного сплита нужны оба класса 0 и 1; соберите больше данных"
            ) from exc
    return TemporalSplit(
        x_train=features.iloc[train_indices].copy(),
        x_test=features.iloc[test_indices].copy(),
        y_train=y_train,
        y_test=y_test,
        train_start=times[train_indices[0]],
        train_end=times[train_indices[-1]],
        test_start=times[test_indices[0]],
        test_end=times[test_indices[-1]],
    )


def calculate_scale_pos_weight(labels: Sequence[int]) -> float:
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Ожидаются бинарные метки 0 и 1")
    positives: int = sum(labels)
    negatives: int = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("В выборке должны присутствовать оба класса")
    return negatives / positives


def recall_at_fpr(y_true: Sequence[int], y_proba: Sequence[float], max_fpr: float = 0.01) -> float:
    if not math.isfinite(max_fpr) or not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr должен быть в диапазоне [0, 1]")
    if len(y_true) != len(y_proba):
        raise ValueError("Число меток и предсказаний должно совпадать")
    calculate_scale_pos_weight(y_true)
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in y_proba):
        raise ValueError("Вероятности должны быть конечными числами в [0, 1]")
    positives: int = sum(y_true)
    negatives: int = len(y_true) - positives
    precision_values: Sequence[float]
    recall_values: Sequence[float]
    thresholds: Sequence[float]
    precision_values, recall_values, thresholds = precision_recall_curve(y_true, y_proba)
    best_recall: float = 0.0
    threshold: float
    # Порог включает все одинаковые оценки одновременно; FPR считаем по отрицательному классу.
    for threshold in thresholds:
        false_positives: int = sum(
            label == 0 and score >= threshold for label, score in zip(y_true, y_proba, strict=True)
        )
        true_positives: int = sum(
            label == 1 and score >= threshold for label, score in zip(y_true, y_proba, strict=True)
        )
        if false_positives / negatives <= max_fpr:
            best_recall = max(best_recall, true_positives / positives)
    return best_recall


def train_model(
    dataset_path: Path = DATASET_PATH, *, model_name: str = MODEL_NAME
) -> tuple[str, dict[str, float]]:
    logger: logging.Logger = logging.getLogger(__name__)
    features: DataFrame
    labels: list[int]
    timestamps: list[datetime]
    features, labels, timestamps = load_dataset(dataset_path)
    split: TemporalSplit = chronological_split(features, labels, timestamps)
    x_train: DataFrame = split.x_train
    x_test: DataFrame = split.x_test
    y_train: list[int] = split.y_train
    y_test: list[int] = split.y_test
    split_params: dict[str, str | int | float] = {
        "split_strategy": "chronological",
        "test_size_requested": 0.2,
        "test_size_actual": len(y_test) / len(labels),
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "train_start_utc": split.train_start.isoformat(),
        "train_end_utc": split.train_end.isoformat(),
        "test_start_utc": split.test_start.isoformat(),
        "test_end_utc": split.test_end.isoformat(),
    }
    logger.info(
        "Временной сплит: train [%s, %s], test [%s, %s] | fraud_rate train=%.4f, test=%.4f",
        split.train_start.isoformat(),
        split.train_end.isoformat(),
        split.test_start.isoformat(),
        split.test_end.isoformat(),
        sum(y_train) / len(y_train),
        sum(y_test) / len(y_test),
    )
    # Вес считается только по train; test не участвует в подборе параметров.
    weight: float = calculate_scale_pos_weight(y_train)
    params: dict[str, int | float] = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "max_depth": 4,
        "num_leaves": 15,
        "scale_pos_weight": weight,
    }
    classifier: LGBMClassifier = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        scale_pos_weight=weight,
        random_state=42,
        verbose=-1,
    )
    classifier.fit(x_train, y_train, feature_name=list(FEATURES))
    probabilities: Sequence[Sequence[float]] = cast(
        Sequence[Sequence[float]], classifier.predict_proba(x_test)
    )
    scores: list[float] = [float(pair[1]) for pair in probabilities]
    metrics: dict[str, float] = {
        "pr_auc": float(average_precision_score(y_test, scores)),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "recall_at_fpr_1pct": recall_at_fpr(y_test, scores),
    }
    logger.info("Train: %d | test: %d | метрики: %s", len(y_train), len(y_test), metrics)
    tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    mlflow.set_experiment(model_name)
    with mlflow.start_run(run_name="lgbm-baseline"):
        mlflow.log_params({**params, **split_params})
        mlflow.log_param("random_state", 42)
        mlflow.log_metrics(metrics)
        train_probabilities: NDArray[float64] = cast(
            NDArray[float64], classifier.predict_proba(x_train)
        )
        model_info: ModelInfo = mlflow.lightgbm.log_model(
            classifier,
            artifact_path="model",
            registered_model_name=model_name,
            metadata={"feature_names": list(FEATURES)},
            signature=infer_signature(x_train, train_probabilities[:, 1]),
            input_example=x_train.head(3),
        )
        if model_info.registered_model_version is None:
            raise ValueError("MLflow не вернул версию зарегистрированной модели")
        version: str = str(model_info.registered_model_version)
    logger.info(
        "Модель зарегистрирована: %s, версия %s, PR-AUC=%.2f",
        model_name,
        version,
        metrics["pr_auc"],
    )
    return version, metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--model-name", default=MODEL_NAME)
    args = parser.parse_args(argv)
    load_dotenv(PROJECT_ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger: logging.Logger = logging.getLogger(__name__)
    try:
        train_model(args.dataset, model_name=args.model_name)
    except (OSError, ValueError, MlflowException, LightGBMError) as exc:
        logger.error("Обучение не выполнено: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
