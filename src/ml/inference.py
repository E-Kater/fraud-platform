"""Один контракт predict_proba для локального LightGBM, ONNX Runtime и Triton."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import httpx
import numpy as np
from lightgbm import Booster

from src.ml.common import FEATURE_NAMES, ProbabilityModel


def read_manifest(directory: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads((directory / "manifest.json").read_text())
    if manifest["feature_names"] != list(FEATURE_NAMES) or manifest["classes"] != [0, 1]:
        raise ValueError("Артефакт имеет несовместимые фичи или классы")
    for name in ("model.onnx", "lightgbm.txt"):
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if actual != manifest["sha256"][name]:
            raise ValueError(f"Контрольная сумма {name} не совпадает с manifest")
    return manifest


class LightGBMModel:
    def __init__(self, path: Path, threads: int = 1) -> None:
        self.booster = Booster(model_file=str(path))
        self.threads = threads
        if self.booster.feature_name() != list(FEATURE_NAMES):
            raise ValueError("Порядок фич LightGBM не совпадает с API")

    def predict_proba(self, rows: list[list[float]]) -> Sequence[Sequence[float]]:
        values = np.asarray(rows, dtype=np.float64)
        scores = np.asarray(self.booster.predict(values, num_threads=self.threads))
        return cast(Sequence[Sequence[float]], np.column_stack((1 - scores, scores)))


class ONNXModel:
    def __init__(self, path: Path, threads: int = 1, profile_prefix: str | None = None) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if profile_prefix:
            options.enable_profiling = True
            options.profile_file_prefix = profile_prefix
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        metadata = self.session.get_modelmeta().custom_metadata_map
        if json.loads(metadata["feature_names"]) != list(FEATURE_NAMES):
            raise ValueError("Порядок фич ONNX не совпадает с API")
        if self.session.get_inputs()[0].shape != [None, len(FEATURE_NAMES)]:
            raise ValueError("Ожидается ONNX input [N, 9]")

    def predict_proba(self, rows: list[list[float]]) -> Sequence[Sequence[float]]:
        inputs = np.asarray(rows, dtype=np.float32)
        output = self.session.run(["probabilities"], {"features": inputs})[0]
        return cast(Sequence[Sequence[float]], output)


class TritonModel:
    def __init__(self, url: str, version: str) -> None:
        self.client = httpx.Client(base_url=url.rstrip("/"), timeout=15.0)
        self.path = f"/v2/models/fraud_lightgbm/versions/{version}"
        self.client.get(f"{self.path}/ready").raise_for_status()

    def predict_proba(self, rows: list[list[float]]) -> Sequence[Sequence[float]]:
        inputs = np.asarray(rows, dtype=np.float32)
        response = self.client.post(
            f"{self.path}/infer",
            json={
                "inputs": [
                    {
                        "name": "features",
                        "shape": list(inputs.shape),
                        "datatype": "FP32",
                        "data": inputs.ravel().tolist(),
                    }
                ],
                "outputs": [{"name": "probabilities"}],
            },
        )
        response.raise_for_status()
        result = response.json()["outputs"][0]
        if result["name"] != "probabilities" or result["shape"] != [len(rows), 2]:
            raise ValueError("Triton вернул несовместимую форму probabilities")
        return cast(Sequence[Sequence[float]], np.asarray(result["data"]).reshape(len(rows), 2))

    def close(self) -> None:
        self.client.close()


def load_artifact_model(
    backend: str, directory: Path, threads: int = 1, triton_url: str = "http://localhost:8001"
) -> tuple[ProbabilityModel, str]:
    if threads < 1:
        raise ValueError("INFERENCE_THREADS должен быть >= 1")
    manifest = read_manifest(directory)
    version = str(manifest["model_version"])
    model: ProbabilityModel
    if backend == "lightgbm":
        model = LightGBMModel(directory / "lightgbm.txt", threads)
    elif backend == "onnx":
        model = ONNXModel(directory / "model.onnx", threads)
    elif backend == "triton":
        model = TritonModel(triton_url, version)
    else:
        raise ValueError(f"Неизвестный INFERENCE_BACKEND: {backend}")
    return model, version
