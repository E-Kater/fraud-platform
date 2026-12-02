"""Проверки загрузки, метрик и регистрации без обучения и сервера MLflow."""

import csv
from pathlib import Path
from unittest.mock import ANY, MagicMock, sentinel

import numpy as np
import pytest
from numpy.typing import NDArray
from pandas import DataFrame  # type: ignore[import-untyped]

from src.ml import train
from src.ml.common import FEATURE_NAMES as FEATURES
from src.ml.common import MODEL_NAME


def write_training_csv(path: Path, row_count: int = 50) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer: csv.DictWriter[str] = csv.DictWriter(
            csv_file, fieldnames=[*reversed(FEATURES), "is_fraud", "event_id"]
        )
        writer.writeheader()
        for index in range(row_count):
            row: dict[str, object] = dict.fromkeys(FEATURES, 0)
            row["amount"] = 100.0 + index
            row["is_fraud"] = int(index % 5 == 0)
            row["event_id"] = f"event_{index}"
            writer.writerow(row)


def test_load_dataset_shape_and_feature_order(tmp_path: Path) -> None:
    path: Path = tmp_path / "dataset.csv"
    write_training_csv(path)

    features: DataFrame
    labels: list[int]
    features, labels = train.load_dataset(path)

    assert isinstance(features, DataFrame)
    assert features.shape == (50, 9)
    assert list(features.columns) == list(FEATURES)
    assert features.loc[0, "amount"] == 100.0
    assert features.drop(columns="amount").eq(0.0).all().all()
    assert len(labels) == 50
    assert sum(labels) == 10


def test_load_dataset_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Датасет не найден"):
        train.load_dataset(tmp_path / "missing.csv")


def test_load_dataset_rejects_missing_columns(tmp_path: Path) -> None:
    path: Path = tmp_path / "dataset.csv"
    path.write_text("amount,is_fraud\n100,0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="отсутствуют колонки"):
        train.load_dataset(path)


def test_load_dataset_rejects_nan(tmp_path: Path) -> None:
    path: Path = tmp_path / "dataset.csv"
    write_training_csv(path)
    path.write_text(path.read_text(encoding="utf-8").replace("100.0", "NaN"), encoding="utf-8")

    with pytest.raises(ValueError, match="строка CSV 2.*NaN/Inf"):
        train.load_dataset(path)


def test_recall_at_fpr_with_overlapping_scores() -> None:
    labels: list[int] = [0, 0, 1, 1]
    scores: list[float] = [0.1, 0.8, 0.6, 0.9]

    assert train.recall_at_fpr(labels, scores, max_fpr=0.01) == 0.5
    assert train.recall_at_fpr(labels, scores, max_fpr=0.5) == 1.0


def test_recall_at_fpr_with_perfect_separation() -> None:
    assert train.recall_at_fpr([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9]) == 1.0


def test_recall_at_fpr_can_be_zero() -> None:
    assert train.recall_at_fpr([0, 0, 1, 1], [0.9, 0.8, 0.6, 0.7]) == 0.0


def test_recall_at_fpr_does_not_split_tied_scores() -> None:
    assert train.recall_at_fpr([0, 1], [0.8, 0.8]) == 0.0


def test_scale_pos_weight() -> None:
    assert train.calculate_scale_pos_weight([0, 0, 0, 1]) == 3.0


@pytest.mark.parametrize("labels", [[], [0, 0], [1, 1], [0, 2]])
def test_scale_pos_weight_rejects_invalid_labels(labels: list[int]) -> None:
    with pytest.raises(ValueError):
        train.calculate_scale_pos_weight(labels)


def test_train_logs_metrics_and_registers_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path: Path = tmp_path / "dataset.csv"
    write_training_csv(path)
    classifier: MagicMock = MagicMock()

    def predict_proba(features: DataFrame) -> NDArray[np.float64]:
        return np.tile([0.8, 0.2], (len(features), 1))

    classifier.predict_proba.side_effect = predict_proba
    factory: MagicMock = MagicMock(return_value=classifier)
    flow: MagicMock = MagicMock()
    infer_signature: MagicMock = MagicMock(return_value=sentinel.signature)
    flow.lightgbm.log_model.return_value.registered_model_version = "7"
    monkeypatch.setattr(train, "LGBMClassifier", factory)
    monkeypatch.setattr(train, "mlflow", flow)
    monkeypatch.setattr(train, "infer_signature", infer_signature)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.invalid:5000")

    version: str
    metrics: dict[str, float]
    version, metrics = train.train_model(path)

    assert version == "7"
    assert set(metrics) == {"pr_auc", "roc_auc", "recall_at_fpr_1pct"}
    assert factory.call_args.kwargs["scale_pos_weight"] == 4.0
    classifier.fit.assert_called_once()
    assert classifier.predict_proba.call_count == 2
    train_features: DataFrame = classifier.fit.call_args.args[0]
    test_features: DataFrame = classifier.predict_proba.call_args_list[0].args[0]
    assert classifier.predict_proba.call_args_list[1].args[0] is train_features
    assert isinstance(train_features, DataFrame)
    assert isinstance(test_features, DataFrame)
    assert train_features.shape == (40, 9)
    assert test_features.shape == (10, 9)
    assert list(train_features.columns) == list(test_features.columns) == list(FEATURES)
    assert set(train_features.index).isdisjoint(test_features.index)
    infer_signature.assert_called_once()
    assert infer_signature.call_args.args[0] is train_features
    signature_scores: NDArray[np.float64] = infer_signature.call_args.args[1]
    assert signature_scores.shape == (40,)
    assert (signature_scores == 0.2).all()
    flow.set_tracking_uri.assert_called_once_with("http://mlflow.invalid:5000")
    flow.set_experiment.assert_called_once_with(MODEL_NAME)
    flow.start_run.assert_called_once_with(run_name="lgbm-baseline")
    flow.log_params.assert_called_once_with(
        {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 4,
            "num_leaves": 15,
            "scale_pos_weight": 4.0,
        }
    )
    flow.log_metrics.assert_called_once_with(metrics)
    flow.lightgbm.log_model.assert_called_once_with(
        classifier,
        artifact_path="model",
        registered_model_name=MODEL_NAME,
        metadata={"feature_names": list(FEATURES)},
        signature=sentinel.signature,
        input_example=ANY,
    )
    example: DataFrame = flow.lightgbm.log_model.call_args.kwargs["input_example"]
    assert isinstance(example, DataFrame)
    assert example.equals(train_features.head(3))


def test_main_exits_one_when_dataset_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "train_model", MagicMock(side_effect=FileNotFoundError("нет CSV")))

    with pytest.raises(SystemExit) as exc:
        train.main()

    assert exc.value.code == 1
