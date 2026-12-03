"""Measure the same LightGBM artifact on CUDA using NVIDIA nvForest."""

import hashlib
import importlib.metadata
import json
import time

import cupy as cp
import numpy as np
import nvforest

from benchmarks.run import ARTIFACTS, REPORTS, batches, measure, write_json
from src.ml.inference import LightGBMModel


def main():
    rows = json.loads((ARTIFACTS / "inputs.json").read_text())
    path = ARTIFACTS / "lightgbm.txt"
    model = nvforest.load_model(path, device="gpu", device_id=0)
    expected = np.asarray(LightGBMModel(path).predict_proba(rows))

    def predict(group):
        features = cp.asarray(group, dtype=cp.float32)
        fraud_probability = cp.asnumpy(model.predict_proba(features))[:, 0]
        return np.column_stack((1 - fraud_probability, fraud_probability))

    actual = predict(rows)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(actual[:, 1] >= 0.5, expected[:, 1] >= 0.5)
    results = {
        "gpu": cp.cuda.runtime.getDeviceProperties(model.device_id)["name"].decode(),
        "nvforest": importlib.metadata.version("nvforest-cu12"),
        "cupy": cp.__version__,
        "treelite": importlib.metadata.version("treelite"),
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "parity_rows": len(rows),
        "max_abs_error_vs_lightgbm": float(np.max(np.abs(actual - expected))),
        "measurement": "Python input to host output, including both CUDA transfers",
        "micro": [],
    }
    for repeat in range(1, 4):
        for batch in (1, 32, 256):
            groups = batches(rows, batch)
            for index in range(100):
                predict(groups[index % len(groups)])
            start = time.perf_counter_ns()
            samples = []
            now = start
            while now - start < 1e9:
                before = time.perf_counter_ns()
                predict(groups[len(samples) % len(groups)])
                now = time.perf_counter_ns()
                samples.append(now - before)
            metrics = measure(samples, (now - start) / 1e9, batch, f"nvforest-{repeat}-{batch}")
            results["micro"].append(dict(metrics, batch=batch, repeat=repeat))
    write_json(REPORTS / "nvforest.json", results)


if __name__ == "__main__":
    main()
