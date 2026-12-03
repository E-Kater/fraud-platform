"""Экспорт неизменяемой версии из MLflow с проверкой численной эквивалентности."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import mlflow.lightgbm
import numpy as np
import onnx
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

from src.ml.common import DATASET_PATH, FEATURE_NAMES, MODEL_NAME, PROJECT_ROOT
from src.ml.inference import LightGBMModel, ONNXModel
from src.ml.train import load_dataset


def export_model(
    model: object, version: str, rows: list[list[float]], output: Path
) -> dict[str, object]:
    if not rows or any(len(row) != len(FEATURE_NAMES) for row in rows):
        raise ValueError("Для parity нужны непустые строки из 9 фич")
    if not version.isdecimal() or int(version) < 1:
        raise ValueError("Нужна положительная числовая версия модели")
    if getattr(model, "feature_name_", None) != list(FEATURE_NAMES):
        raise ValueError("Порядок фич исходной модели несовместим")
    if list(getattr(model, "classes_", [])) != [0, 1]:
        raise ValueError("Экспорт поддерживает бинарные классы [0, 1]")
    output.mkdir(parents=True, exist_ok=True)
    graph = convert_lightgbm(
        model,
        initial_types=[("features", FloatTensorType([None, len(FEATURE_NAMES)]))],
        target_opset=15,
        zipmap=False,
    )
    # Serving uses probabilities only. The converter declares the unused label
    # output with a fixed dimension, which is incompatible with Triton batching.
    for index in reversed(range(len(graph.graph.output))):
        if graph.graph.output[index].name != "probabilities":
            del graph.graph.output[index]
    onnx.helper.set_model_props(
        graph,
        {
            "feature_names": json.dumps(list(FEATURE_NAMES)),
            "model_version": version,
        },
    )
    onnx.checker.check_model(graph)
    onnx.save_model(graph, output / "model.onnx")
    model.booster_.save_model(str(output / "lightgbm.txt"))  # type: ignore[attr-defined]
    native = LightGBMModel(output / "lightgbm.txt")
    runtime = ONNXModel(output / "model.onnx")
    expected = np.asarray(native.predict_proba(rows))
    actual = np.asarray(runtime.predict_proba(rows))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    # Check more than one batch shape, including N=1 and the configured maximum.
    for size in (1, 32, 256):
        batch = [rows[i % len(rows)] for i in range(size)]
        np.testing.assert_allclose(
            runtime.predict_proba(batch), native.predict_proba(batch), rtol=1e-5, atol=1e-6
        )
    manifest: dict[str, object] = {
        "model_version": version,
        "model_uri": f"models:/{MODEL_NAME}/{version}",
        "feature_names": list(FEATURE_NAMES),
        "classes": [0, 1],
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "parity_rows": len(rows),
        "max_abs_error": float(np.max(np.abs(actual - expected))),
        "decision_mismatches_at_0_5": int(
            np.count_nonzero((actual[:, 1] >= 0.5) != (expected[:, 1] >= 0.5))
        ),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("lightgbm", "onnx", "onnxmltools", "onnxruntime", "numpy")
        },
        "sha256": {
            name: hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in ("model.onnx", "lightgbm.txt")
        },
    }
    if manifest["decision_mismatches_at_0_5"]:
        raise ValueError("ONNX изменил решения при пороге 0.5")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    indices = np.linspace(0, len(rows) - 1, min(256, len(rows)), dtype=int)
    (output / "inputs.json").write_text(json.dumps([rows[int(i)] for i in indices]) + "\n")
    repository = output / "model_repository" / "fraud_lightgbm"
    (repository / version).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(output / "model.onnx", repository / version / "model.onnx")
    shutil.copyfile(
        PROJECT_ROOT / "config" / "triton" / "config.pbtxt", repository / "config.pbtxt"
    )
    return manifest


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Immutable MLflow model version")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "inference")
    args = parser.parse_args()
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    client.get_model_version(MODEL_NAME, args.version)
    model = mlflow.lightgbm.load_model(f"models:/{MODEL_NAME}/{args.version}")
    features, _, _ = load_dataset(args.dataset)
    manifest = export_model(model, args.version, features.to_numpy().tolist(), args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
