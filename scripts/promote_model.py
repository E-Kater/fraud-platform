"""Перевод версии модели в Staging/Production; прежний запуск без флагов сохранён."""

import argparse
import os

from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

from src.ml.common import MODEL_NAME, PROJECT_ROOT


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=MODEL_NAME)
    parser.add_argument("--version", default="6")
    parser.add_argument("--stage", choices=("Staging", "Production"), default="Staging")
    args = parser.parse_args()
    client = MlflowClient(tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    client.transition_model_version_stage(
        name=args.name,
        version=args.version,
        stage=args.stage,
        archive_existing_versions=True,
    )
    print(f"OK: {args.name} v{args.version} -> {args.stage}")


if __name__ == "__main__":
    main()
