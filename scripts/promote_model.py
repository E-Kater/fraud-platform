"""Перевод версии модели в стадию Staging/Production."""
from mlflow.tracking import MlflowClient

client = MlflowClient(tracking_uri="http://localhost:5000")
client.transition_model_version_stage(
    name="fraud-lightgbm",
    version="6",
    stage="Staging",
    archive_existing_versions=True,
)
print("OK: fraud-lightgbm v6 -> Staging")