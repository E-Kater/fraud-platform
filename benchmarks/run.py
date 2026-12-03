"""Train a deterministic benchmark fixture and measure the production scoring API."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from threading import Barrier

import httpx
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from src.ml.common import FEATURE_NAMES
from src.ml.export_onnx import export_model
from src.ml.inference import load_artifact_model

ARTIFACTS = Path("artifacts/week6")
REPORTS = Path(os.getenv("WEEK6_REPORT_DIR", "reports/week6"))
INTEGER_FIELDS = {1, 4, 6, 7, 8}


def prepare():
    rng = np.random.default_rng(42)
    size = 10_000
    amount = rng.lognormal(4, 1, size)
    count_hour = rng.poisson(2, size)
    count_day = count_hour + rng.poisson(12, size)
    average = rng.lognormal(4, 0.6, size)
    sum_hour = count_hour * average
    new_merchant = rng.binomial(1, 0.2, size)
    hour = rng.integers(0, 24, size)
    rows = np.column_stack(
        (
            amount,
            count_hour,
            sum_hour,
            count_day * average,
            count_day,
            average,
            new_merchant,
            hour,
            rng.integers(0, 7, size),
        )
    )
    labels = (
        np.log(amount / average)
        + 0.8 * new_merchant
        + 0.12 * count_hour
        + 0.4 * (hour < 5)
        + rng.normal(0, 0.8, size)
        > 2.4
    ).astype(int)
    model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        random_state=42,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(pd.DataFrame(rows[:8000], columns=FEATURE_NAMES), labels[:8000])
    manifest = export_model(model, "1", rows[8000:].tolist(), ARTIFACTS)
    manifest.pop("model_uri")
    manifest["source"] = "benchmarks.run synthetic fixture, seed 42"
    manifest["training_rows"] = 8000
    write_json(ARTIFACTS / "manifest.json", manifest)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def measure(samples, elapsed, batch, raw_name=None):
    if len(samples) < 100:
        raise RuntimeError(f"Too few measurements for p99: {len(samples)}")
    raw_path = None
    if raw_name:
        raw_path = REPORTS / "raw" / f"{raw_name}.npz"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(raw_path, latency_ns=np.asarray(samples, dtype=np.int64))
    return {
        "raw_timings": str(raw_path) if raw_path else None,
        "requests": len(samples),
        "seconds": elapsed,
        "p99_ms": float(np.percentile(samples, 99)) / 1e6,
        "tx_per_s": len(samples) * batch / elapsed,
    }


@contextmanager
def api(backend, triton_url):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(
        os.environ,
        INFERENCE_BACKEND=backend,
        MODEL_ARTIFACT_DIR=str(ARTIFACTS),
        INFERENCE_THREADS="1",
        SCORING_LOG_LEVEL="WARNING",
        FRAUD_THRESHOLD="0.5",
        TRITON_URL=triton_url,
    )
    log = REPORTS / "raw" / f"api-{backend}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with (
        log.open("a") as output,
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.api.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--workers",
                "1",
                "--no-access-log",
            ],
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        ) as process,
    ):
        try:
            with httpx.Client(base_url=url, trust_env=False) as client:
                for _ in range(150):
                    if process.poll() is not None:
                        break
                    try:
                        health = client.get("/health").raise_for_status().json()
                    except httpx.ConnectError:
                        time.sleep(0.2)
                        continue
                    metadata = client.get("/metadata").raise_for_status().json()
                    if health["model_loaded"] and (
                        metadata["backend"],
                        metadata["model_version"],
                    ) == (backend, "1"):
                        yield url
                        return
                    break
            raise RuntimeError(f"API failed to load {backend}; see {log}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def batches(rows, size):
    return [rows[index : index + size] for index in range(0, len(rows), size)]


def http_trial(url, rows, users, batch, duration, warmup, raw_name):
    payloads = [
        {
            key: int(value) if index in INTEGER_FIELDS else value
            for index, (key, value) in enumerate(zip(FEATURE_NAMES, row, strict=True))
        }
        for row in rows
    ]
    groups = batches(payloads, batch)
    endpoint = "/score" if batch == 1 else "/score/batch"
    encoded = [json.dumps(group[0] if batch == 1 else {"transactions": group}) for group in groups]
    window = {}

    def start_window():
        window["start"] = time.perf_counter_ns()
        window["stop"] = window["start"] + int(duration * 1e9)

    barrier = Barrier(users, action=start_window, timeout=max(30, warmup + 15))

    def worker(index):
        samples = []
        with httpx.Client(
            base_url=url, trust_env=False, timeout=10, headers={"Content-Type": "application/json"}
        ) as client:

            def request(sequence):
                start = time.perf_counter_ns()
                response = client.post(endpoint, content=encoded[sequence % len(encoded)])
                elapsed = time.perf_counter_ns() - start
                result = response.raise_for_status().json()
                predictions = [result] if batch == 1 else result["predictions"]
                if len(predictions) != batch or any(
                    item["model_version"] != "1" for item in predictions
                ):
                    raise RuntimeError("Unexpected response from scoring API")
                return elapsed

            sequence = index
            warmup_end = time.perf_counter() + warmup
            while time.perf_counter() < warmup_end:
                request(sequence)
                sequence += 1
            barrier.wait()
            while time.perf_counter_ns() < window["stop"]:
                samples.append(request(sequence))
                sequence += 1
        return samples

    with ThreadPoolExecutor(max_workers=users) as pool:
        samples = [sample for group in pool.map(worker, range(users)) for sample in group]
    elapsed = (time.perf_counter_ns() - window["start"]) / 1e9
    return measure(samples, elapsed, batch, raw_name)


def micro_trial(backend, rows, batch, triton_url, duration, raw_name):
    model, _ = load_artifact_model(backend, ARTIFACTS, 1, triton_url)
    groups = batches(rows, batch)
    try:
        for index in range(100):
            model.predict_proba(groups[index % len(groups)])
        samples = []
        start = time.perf_counter_ns()
        deadline = start + int(duration * 1e9)
        now = start
        while now < deadline:
            before = time.perf_counter_ns()
            model.predict_proba(groups[len(samples) % len(groups)])
            now = time.perf_counter_ns()
            samples.append(now - before)
        return measure(samples, (now - start) / 1e9, batch, raw_name)
    finally:
        if hasattr(model, "close"):
            model.close()


def render(results):
    import matplotlib.pyplot as plt

    lines = [
        "# Неделя 6 · пересчёт с нуля",
        "",
        "Новая синтетическая модель. Прогоны HTTP используют httpx и закрытый цикл.",
        "В таблицах медианы p99 и throughput по повторам. p99 относится к целому запросу.",
        "",
        "| Backend | Клиенты | Batch | p99, мс | Транзакций/с |",
        "|---|---:|---:|---:|---:|",
    ]
    figure, axis = plt.subplots(figsize=(9, 4))
    for backend in results["backends"]:
        group = [run for run in results["http"] if run["backend"] == backend]
        labels, rates = [], []
        for users, batch in sorted({(run["users"], run["batch"]) for run in group}):
            runs = [run for run in group if (run["users"], run["batch"]) == (users, batch)]
            p99 = median(run["p99_ms"] for run in runs)
            rate = median(run["tx_per_s"] for run in runs)
            lines.append(f"| {backend} | {users} | {batch} | {p99:.3f} | {rate:.0f} |")
            labels.append(f"{users} × {batch}")
            rates.append(rate)
        axis.plot(labels, rates, marker="o", label=backend)
    axis.set(xlabel="Клиенты × batch", ylabel="Транзакций/с", yscale="log")
    axis.legend()
    figure.tight_layout()
    figure.savefig(REPORTS / "throughput.svg")
    plt.close(figure)
    lines += [
        "",
        "## Прямой вызов модели",
        "",
        "| Backend | Batch | p99, мс | Транзакций/с |",
        "|---|---:|---:|---:|",
    ]
    for backend in results["backends"]:
        for batch in sorted({run["batch"] for run in results["micro"]}):
            runs = [
                run
                for run in results["micro"]
                if run["backend"] == backend and run["batch"] == batch
            ]
            p99 = median(run["p99_ms"] for run in runs)
            rate = median(run["tx_per_s"] for run in runs)
            lines.append(f"| {backend} | {batch} | {p99:.4f} | {rate:.0f} |")
    (REPORTS / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=("lightgbm", "onnx", "triton"),
        default=["lightgbm", "onnx"],
    )
    parser.add_argument("--triton-url", default="http://localhost:8001")
    parser.add_argument("--duration", type=float, default=10)
    parser.add_argument("--warmup", type=float, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.duration <= 0 or args.warmup < 0 or args.repeats < 1:
        parser.error("Expected positive duration and repeats, and non-negative warmup")
    if args.prepare:
        prepare()
    rows_path = ARTIFACTS / "inputs.json"
    rows = json.loads(rows_path.read_text())
    results = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "host": platform.platform(),
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("httpx", "numpy", "onnxruntime", "lightgbm", "uvicorn")
        },
        "manifest": json.loads((ARTIFACTS / "manifest.json").read_text()),
        "input_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        "backends": args.backends,
        "duration": args.duration,
        "warmup": args.warmup,
        "http": [],
        "micro": [],
    }
    for repeat in range(1, args.repeats + 1):
        order = args.backends if repeat % 2 else args.backends[::-1]
        for backend in order:
            with api(backend, args.triton_url) as url:
                for users in (1, 8):
                    for batch in (1, 32):
                        metrics = http_trial(
                            url,
                            rows,
                            users,
                            batch,
                            args.duration,
                            args.warmup,
                            f"http-{backend}-{repeat}-{users}-{batch}",
                        )
                        results["http"].append(
                            dict(metrics, backend=backend, users=users, batch=batch, repeat=repeat)
                        )
                        print(backend, repeat, users, batch, metrics, flush=True)
            for batch in (1, 32):
                metrics = micro_trial(
                    backend,
                    rows,
                    batch,
                    args.triton_url,
                    1,
                    f"micro-{backend}-{repeat}-{batch}",
                )
                results["micro"].append(dict(metrics, backend=backend, batch=batch, repeat=repeat))
            write_json(REPORTS / "results.json", results)
    render(results)


if __name__ == "__main__":
    main()
