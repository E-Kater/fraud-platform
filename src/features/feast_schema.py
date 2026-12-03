"""Общий контракт Parquet-экспорта, Feast и API."""

from datetime import timedelta
from pathlib import Path

from src.ml.common import FEATURE_NAMES, PROJECT_ROOT

FEAST_REPO: Path = PROJECT_ROOT / "feast_repo"
FEAST_PARQUET: Path = PROJECT_ROOT / "data" / "feast" / "features.parquet"
VIEW_NAME = "user_transaction_features"
FEATURE_TTL = timedelta(hours=1)
INTEGER_FEATURES = frozenset(
    {"tx_count_1h", "tx_count_24h", "is_new_merchant", "hour_of_day", "day_of_week"}
)
FEATURE_REFERENCES = [f"{VIEW_NAME}:{name}" for name in FEATURE_NAMES]
