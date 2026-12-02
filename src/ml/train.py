"""Обучение baseline LightGBM и регистрация артефакта в MLflow."""

import csv
import logging
import math
import os
from collections.abc import Sequence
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
from sklearn.model_selection import train_test_split

from src.ml.common import (
    DATASET_PATH,
    MODEL_NAME,
    PROJECT_ROOT,
)
from src.ml.common import FEATURE_NAMES as FEATURES


def load_dataset(path: Path = DATASET_PATH) -> tuple[DataFrame, list[int]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Датасет не найден: {path}. Сначала запустите features.build_dataset"
        )
    features: list[list[float]] = []
    labels: list[int] = []
    with path.open(encoding="utf-8", newline="") as csv_file:
        reader: csv.DictReader[str] = csv.DictReader(csv_file)
        missing: set[str] = set((*FEATURES, "is_fraud")) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"В CSV отсутствуют колонки: {', '.join(sorted(missing))}")
        line_number: int
        row: dict[str, str]
        for line_number, row in enumerate(reader, start=2):
            try:
                values: list[float] = [float(row[name]) for name in FEATURES]
                label: int = int(row["is_fraud"])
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
    if not labels:
        raise ValueError("CSV не содержит транзакций")
    return DataFrame(features, columns=list(FEATURES), dtype="float64"), labels


def calculate_scale_pos_weight(labels: Sequence[int]) -> float:
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Ожидаются бинарные метки 0 и 1")
    positives: int = sum(labels)
    negatives: int = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("В выборке должны присутствовать оба класса")
    return negatives / positives


def recall_at_fpr(
    y_true: Sequence[int], y_proba: Sequence[float], max_fpr: float = 0.01
) -> float:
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
            label == 0 and score >= threshold
            for label, score in zip(y_true, y_proba, strict=True)
        )
        true_positives: int = sum(
            label == 1 and score >= threshold
            for label, score in zip(y_true, y_proba, strict=True)
        )
        if false_positives / negatives <= max_fpr:
            best_recall = max(best_recall, true_positives / positives)
    return best_recall


def train_model(dataset_path: Path = DATASET_PATH) -> tuple[str, dict[str, float]]:
    logger: logging.Logger = logging.getLogger(__name__)
    features: DataFrame
    labels: list[int]
    features, labels = load_dataset(dataset_path)
    x_train: DataFrame
    x_test: DataFrame
    y_train: list[int]
    y_test: list[int]
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=42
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
    mlflow.set_experiment(MODEL_NAME)
    with mlflow.start_run(run_name="lgbm-baseline"):
        mlflow.log_params(params)
        mlflow.log_param("random_state", 42)
        mlflow.log_metrics(metrics)
        train_probabilities: NDArray[float64] = cast(
            NDArray[float64], classifier.predict_proba(x_train)
        )
        model_info: ModelInfo = mlflow.lightgbm.log_model(
            classifier,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            metadata={"feature_names": list(FEATURES)},
            signature=infer_signature(x_train, train_probabilities[:, 1]),
            input_example=x_train.head(3),
        )
        if model_info.registered_model_version is None:
            raise ValueError("MLflow не вернул версию зарегистрированной модели")
        version: str = str(model_info.registered_model_version)
    logger.info(
        "Модель зарегистрирована: fraud-lightgbm, версия %s, PR-AUC=%.2f",
        version,
        metrics["pr_auc"],
    )
    return version, metrics


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger: logging.Logger = logging.getLogger(__name__)
    try:
        train_model()
    except (OSError, ValueError, MlflowException, LightGBMError) as exc:
        logger.error("Обучение не выполнено: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
