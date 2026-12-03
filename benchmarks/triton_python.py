"""Prepare and run Triton's standalone server from the nvidia-pytriton wheel."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import onnxruntime

from benchmarks.run import ARTIFACTS, write_json
from src.ml.inference import LightGBMModel, TritonModel


def check_parity(url, report_dir):
    rows = json.loads((ARTIFACTS / "inputs.json").read_text())
    reference = LightGBMModel(ARTIFACTS / "lightgbm.txt")
    triton = TritonModel(url, "1")
    errors = {}
    try:
        for size in (1, 32, 256):
            expected = np.asarray(reference.predict_proba(rows[:size]))
            try:
                actual = np.asarray(triton.predict_proba(rows[:size]))
            except httpx.HTTPStatusError as error:
                error.add_note(error.response.text)
                raise
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(actual[:, 1] >= 0.5, expected[:, 1] >= 0.5)
            errors[size] = float(np.max(np.abs(actual - expected)))
    finally:
        triton.close()
    write_json(report_dir / "parity.json", errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distribution", type=Path, required=True)
    parser.add_argument("--backend-numpy", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18001)
    parser.add_argument("--duration", default="10")
    parser.add_argument("--warmup", default="3")
    parser.add_argument("--repeats", default="3")
    args = parser.parse_args()
    server = args.distribution.resolve() / "pytriton" / "tritonserver"
    root = ARTIFACTS / "triton_python_repository"
    model = root / "fraud_lightgbm"
    version = model / "1"
    version.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ARTIFACTS / "model.onnx", version / "model.onnx")
    shutil.copyfile(Path(__file__).with_name("triton_python_model.py"), version / "model.py")
    config = Path("config/triton/config.pbtxt").read_text().splitlines()
    python_config = "\n".join(
        line.replace('backend: "onnxruntime"', 'backend: "python"')
        for line in config
        if not line.startswith("parameters ")
    )
    (model / "config.pbtxt").write_text(python_config + "\n")
    backend_dir = ARTIFACTS / "triton_python_backends" / "python"
    backend_dir.mkdir(parents=True, exist_ok=True)
    for dependency in (server / "backends" / "python").iterdir():
        if dependency.is_file():
            shutil.copyfile(dependency, backend_dir / dependency.name)
    stub = backend_dir / "triton_python_backend_stub"
    shutil.copyfile(
        server
        / "python_backend_stubs"
        / f"{sys.version_info.major}.{sys.version_info.minor}"
        / "triton_python_backend_stub",
        stub,
    )
    stub.chmod(0o755)
    url = f"http://127.0.0.1:{args.port}"
    report_dir = Path("reports/week6/triton_python")
    log = report_dir / "raw" / "triton.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    site_packages = Path(onnxruntime.__file__).resolve().parents[1]
    (version / "site_packages.txt").write_text(str(site_packages) + "\n")
    # The embedded interpreter imports the backend utilities before the model.
    # Their NumPy dependency must be visible on the backend's own search path.
    for package in ("numpy", "numpy.libs"):
        link = backend_dir / package
        target = args.backend_numpy.resolve() / package
        if not target.is_dir():
            raise RuntimeError(f"NumPy dependency missing: {target}")
        if link.is_symlink() and link.readlink() != target:
            link.unlink()
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)
    command = [
        str(server / "bin" / "tritonserver"),
        "--model-repository",
        str(root.resolve()),
        "--backend-directory",
        str(backend_dir.parent.resolve()),
        "--http-address",
        "127.0.0.1",
        "--http-port",
        str(args.port),
        "--allow-grpc=false",
        "--allow-metrics=false",
    ]
    libs = args.distribution.resolve() / "nvidia_pytriton.libs"
    env = dict(
        os.environ,
        LD_LIBRARY_PATH=os.pathsep.join(
            path for path in (str(libs), os.getenv("LD_LIBRARY_PATH")) if path
        ),
    )
    with (
        log.open("w") as log_file,
        subprocess.Popen(command, env=env, stdout=log_file, stderr=subprocess.STDOUT) as process,
    ):
        try:
            with httpx.Client(base_url=url, trust_env=False) as client:
                for _ in range(100):
                    if process.poll() is not None:
                        break
                    try:
                        if client.get("/v2/models/fraud_lightgbm/versions/1/ready").is_success:
                            break
                    except httpx.ConnectError:
                        pass
                    time.sleep(0.2)
                else:
                    raise RuntimeError(f"Triton timed out; see {log}")
                client.get("/v2/models/fraud_lightgbm/versions/1/ready").raise_for_status()
                details = client.get("/v2").raise_for_status().json()
                write_json(report_dir / "server.json", details)
            check_parity(url, report_dir)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.run",
                    "--backends",
                    "triton",
                    "--triton-url",
                    url,
                    "--duration",
                    args.duration,
                    "--warmup",
                    args.warmup,
                    "--repeats",
                    args.repeats,
                ],
                env=dict(os.environ, WEEK6_REPORT_DIR=str(report_dir)),
                check=True,
            )
            with httpx.Client(base_url=url, trust_env=False) as client:
                stats = client.get("/v2/models/fraud_lightgbm/versions/1/stats")
                write_json(report_dir / "server_stats.json", stats.raise_for_status().json())
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    main()
