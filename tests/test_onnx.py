"""Real LightGBM → ONNX conversion; optional inference dependencies required."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from lightgbm import LGBMClassifier
from pandas import DataFrame  # type: ignore[import-untyped]

from src.ml.common import FEATURE_NAMES, positive_probabilities
from src.ml.inference import load_artifact_model, read_manifest


@pytest.fixture
def bundle(tmp_path: Path) -> tuple[Path, list[list[float]]]:
    pytest.importorskip("onnxmltools")
    pytest.importorskip("onnxruntime")
    from src.ml.export_onnx import export_model

    rows = [[1000.0 + i * 1000, i % 4, 0, 0, i % 8, 0, 1, i % 24, i % 7] for i in range(40)]
    features = DataFrame(rows, columns=list(FEATURE_NAMES), dtype="float64")
    model = LGBMClassifier(
        n_estimators=7, num_leaves=3, min_child_samples=2, n_jobs=1, verbosity=-1
    )
    model.fit(features, [int(i >= 20) for i in range(40)])
    export_model(model, "17", rows, tmp_path)
    return tmp_path, rows


def test_export_preserves_probabilities_and_manifest(
    bundle: tuple[Path, list[list[float]]],
) -> None:
    directory, rows = bundle
    native, version = load_artifact_model("lightgbm", directory)
    runtime, onnx_version = load_artifact_model("onnx", directory)
    assert version == onnx_version == "17"
    for batch in (rows[:1], rows[:32], rows):
        np.testing.assert_allclose(
            positive_probabilities(runtime, batch), positive_probabilities(native, batch), atol=1e-6
        )
    manifest = read_manifest(directory)
    assert manifest["decision_mismatches_at_0_5"] == 0
    assert (directory / "model_repository/fraud_lightgbm/17/model.onnx").read_bytes() == (
        directory / "model.onnx"
    ).read_bytes()


def test_rejects_tampered_model(bundle: tuple[Path, list[list[float]]]) -> None:
    directory, _ = bundle
    (directory / "model.onnx").write_bytes(b"not the exported model")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        load_artifact_model("onnx", directory)


def test_rejects_reordered_features(bundle: tuple[Path, list[list[float]]]) -> None:
    directory, _ = bundle
    manifest = read_manifest(directory)
    manifest["feature_names"] = list(reversed(FEATURE_NAMES))
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="несовместимые фичи"):
        load_artifact_model("onnx", directory)


def test_export_rejects_non_binary_classes(tmp_path: Path) -> None:
    pytest.importorskip("onnxmltools")
    from src.ml.export_onnx import export_model

    model = MagicMock(feature_name_=list(FEATURE_NAMES), classes_=[1, 2])
    with pytest.raises(ValueError, match="бинарные классы"):
        export_model(model, "17", [[1.0] * 9], tmp_path)


def test_real_onnx_api_single_and_batch(
    bundle: tuple[Path, list[list[float]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.api.main import create_app

    directory, rows = bundle
    monkeypatch.setenv("MODEL_ARTIFACT_DIR", str(directory))
    monkeypatch.setenv("INFERENCE_BACKEND", "onnx")
    integer_features = {
        "tx_count_1h",
        "tx_count_24h",
        "is_new_merchant",
        "hour_of_day",
        "day_of_week",
    }
    payloads = [
        {
            name: int(value) if name in integer_features else value
            for name, value in zip(FEATURE_NAMES, row, strict=True)
        }
        for row in rows[:4]
    ]
    with TestClient(create_app()) as client:
        assert client.get("/health").json()["model_loaded"] is True
        single = [client.post("/score", json=payload).json() for payload in payloads]
        batch = client.post("/score/batch", json={"transactions": payloads})
        assert batch.status_code == 200
        assert single == batch.json()["predictions"]
        assert all(item["model_version"] == "17" for item in single)
