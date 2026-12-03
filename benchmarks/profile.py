"""Check CPU memory and identify where ONNX Runtime actually runs its operators."""

import argparse
import importlib.metadata
import json
import threading
import time
from collections import Counter

import numpy as np
import onnxruntime as ort
import psutil

from benchmarks.run import ARTIFACTS, REPORTS, batches, measure, write_json
from src.ml.inference import LightGBMModel, ONNXModel


def memory(backend, rows):
    process = psutil.Process()
    baseline = process.memory_info().rss
    peak = baseline
    stop = threading.Event()

    def sample():
        nonlocal peak
        while not stop.wait(0.005):
            peak = max(peak, process.memory_info().rss)

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        model = (
            LightGBMModel(ARTIFACTS / "lightgbm.txt")
            if backend == "lightgbm"
            else ONNXModel(ARTIFACTS / "model.onnx")
        )
        deadline = time.perf_counter() + 5
        while time.perf_counter() < deadline:
            model.predict_proba(rows)
        peak = max(peak, process.memory_info().rss)
    finally:
        stop.set()
        sampler.join()
    write_json(
        REPORTS / f"memory_{backend}.json",
        {
            "baseline_rss_bytes": baseline,
            "peak_rss_bytes": peak,
            "delta_rss_bytes": peak - baseline,
            "batch": len(rows),
            "sample_interval_seconds": 0.005,
            "duration_seconds": 5,
        },
    )


def session(providers, profile=False):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_profiling = profile
    options.profile_file_prefix = str(REPORTS / "ort_trace")
    return ort.InferenceSession(
        str(ARTIFACTS / "model.onnx"), sess_options=options, providers=providers
    )


def nodes(runtime, features):
    for _ in range(10):
        runtime.run(["probabilities"], {"features": features})
    with open(runtime.end_profiling()) as trace:
        events = json.load(trace)
    counts = Counter(
        (event["args"]["op_name"], event["args"]["provider"])
        for event in events
        if event.get("cat") == "Node" and "provider" in event.get("args", {})
    )
    return [
        {"operator": op, "provider": provider, "calls": count}
        for (op, provider), count in sorted(counts.items())
    ]


def placement(rows, cuda):
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda else ["CPUExecutionProvider"]
    )
    features = np.asarray(rows, dtype=np.float32)
    runtime = session(providers, profile=True)
    enabled = runtime.get_providers()
    operators = nodes(runtime, features)
    result = {
        "runtime": ort.__version__,
        "available": ort.get_available_providers(),
        "requested": providers,
        "enabled": enabled,
        "operators": operators,
    }
    if cuda:
        try:
            result["cudnn_package"] = importlib.metadata.version("nvidia-cudnn-cu12")
        except importlib.metadata.PackageNotFoundError:
            result["cudnn_package"] = None
        result["tree_uses_cuda"] = any(
            item["operator"].startswith("TreeEnsemble") and item["provider"] == providers[0]
            for item in operators
        )
        filename = "cuda.json"
    else:
        filename = "ort_nodes.json"
    write_json(REPORTS / filename, result)
    if not cuda or "CUDAExecutionProvider" not in enabled:
        return
    runtime = session(providers)
    cpu = session(["CPUExecutionProvider"])
    expected = cpu.run(["probabilities"], {"features": features})[0]
    actual = runtime.run(["probabilities"], {"features": features})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(actual[:, 1] >= 0.5, expected[:, 1] >= 0.5)
    result["max_abs_error_vs_ort_cpu"] = float(np.max(np.abs(actual - expected)))
    trials = []
    for repeat in range(1, 4):
        sessions = [("cpu", cpu), ("cuda_provider", runtime)]
        if repeat % 2 == 0:
            sessions.reverse()
        for backend, candidate in sessions:
            for batch in (1, 32):
                inputs = [{"features": group} for group in batches(features, batch)]
                for index in range(100):
                    candidate.run(["probabilities"], inputs[index % len(inputs)])
                start = time.perf_counter_ns()
                samples = []
                now = start
                while now - start < 1e9:
                    before = time.perf_counter_ns()
                    candidate.run(["probabilities"], inputs[len(samples) % len(inputs)])
                    now = time.perf_counter_ns()
                    samples.append(now - before)
                metrics = measure(
                    samples, (now - start) / 1e9, batch, f"ort-{backend}-{repeat}-{batch}"
                )
                trials.append(dict(metrics, backend=backend, batch=batch, repeat=repeat))
    result["micro"] = trials
    write_json(REPORTS / filename, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("onnx-nodes", "cuda", "onnx", "lightgbm"))
    args = parser.parse_args()
    rows = json.loads((ARTIFACTS / "inputs.json").read_text())
    if args.backend in ("onnx", "lightgbm"):
        memory(args.backend, rows[:32])
    else:
        placement(rows, args.backend == "cuda")


if __name__ == "__main__":
    main()
