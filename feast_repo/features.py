"""Описание фич транзакций для Feast CLI и Python SDK."""

from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float32, Int64

from src.features.feast_schema import FEAST_PARQUET, FEATURE_TTL, INTEGER_FEATURES, VIEW_NAME
from src.ml.common import FEATURE_NAMES

user = Entity(name="user_id", join_keys=["user_id"], value_type=ValueType.STRING)


def make_feature_view(path: Path) -> FeatureView:
    return FeatureView(
        name=VIEW_NAME,
        entities=[user],
        ttl=FEATURE_TTL,
        schema=[
            Field(name=name, dtype=Int64 if name in INTEGER_FEATURES else Float32)
            for name in FEATURE_NAMES
        ],
        source=FileSource(
            name="user_stats_source",
            path=str(path.resolve()),
            timestamp_field="event_timestamp",
            created_timestamp_column="created_timestamp",
        ),
        tags={"team": "risk"},
    )


user_transaction_features = make_feature_view(FEAST_PARQUET)
