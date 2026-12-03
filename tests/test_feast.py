"""Parquet и Redis используют один снимок фич и сохраняют историю в offline store."""

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import fakeredis
import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest
from sklearn.linear_model import LinearRegression

from src.api.features_router import read_features
from src.features.build_dataset import export_for_feast
from src.features.feast_schema import FEATURE_REFERENCES, FEATURE_TTL, INTEGER_FEATURES, VIEW_NAME
from src.ml.common import FEATURE_NAMES

if TYPE_CHECKING:
    from feast import FeatureStore


@pytest.fixture
def feast_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple["FeatureStore", fakeredis.FakeRedis, datetime]:
    pytest.importorskip("feast")
    from feast import FeatureStore

    from feast_repo.features import make_feature_view, user

    now = datetime.now(UTC).replace(microsecond=0)
    csv_path = tmp_path / "dataset.csv"
    parquet_path = tmp_path / "features.parquet"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["user_id", "timestamp", *FEATURE_NAMES])
        writer.writeheader()
        for user_id, minutes, value in [("user_42", 25, 3), ("user_7", 15, 5), ("user_42", 5, 9)]:
            writer.writerow(
                {
                    "user_id": user_id,
                    "timestamp": (now - timedelta(minutes=minutes)).isoformat(),
                    **{
                        feature: (value if feature in INTEGER_FEATURES else value + 0.125)
                        for feature in FEATURE_NAMES
                    },
                }
            )

    assert export_for_feast(csv_path, parquet_path) == 3
    (tmp_path / "feature_store.yaml").write_text(
        "project: fraud_test\nregistry: registry.db\nprovider: local\n"
        "entity_key_serialization_version: 2\noffline_store:\n  type: file\n"
        "online_store:\n  type: redis\n  connection_string: localhost:6379\n",
        encoding="utf-8",
    )
    redis = fakeredis.FakeRedis()
    monkeypatch.setattr("feast.infra.online_stores.redis.Redis", lambda **_: redis)
    store = FeatureStore(repo_path=str(tmp_path))
    store.apply([user, make_feature_view(parquet_path)])
    return store, redis, now


def test_offline_online_parity(
    feast_fixture: tuple["FeatureStore", fakeredis.FakeRedis, datetime],
) -> None:
    store, _, now = feast_fixture
    store.materialize_incremental(end_date=now, feature_views=[VIEW_NAME])
    entity_df = pd.DataFrame(
        {
            "user_id": ["user_42", "user_7", "user_42"],
            "event_timestamp": [now - timedelta(minutes=20), now, now],
        }
    )
    offline = store.get_historical_features(
        entity_df=entity_df, features=FEATURE_REFERENCES
    ).to_df()
    assert offline.loc[0, "amount"] == pytest.approx(3.125)
    assert offline.loc[2, "amount"] == pytest.approx(9.125)

    model = LinearRegression().fit(offline.loc[:1, list(FEATURE_NAMES)].to_numpy(), [0.2, 0.8])
    online = read_features(store, "user_42", now)
    assert online.event_timestamp == now - timedelta(minutes=5)
    np.testing.assert_array_equal(
        offline.loc[2, list(FEATURE_NAMES)].to_numpy(dtype=float),
        [online.features[name] for name in FEATURE_NAMES],
    )
    offline_prediction = model.predict(offline.loc[[2], list(FEATURE_NAMES)].to_numpy())[0]
    online_prediction = model.predict([[online.features[name] for name in FEATURE_NAMES]])[0]
    assert abs(offline_prediction - online_prediction) < 1e-5

    assert read_features(store, "user_42", now + FEATURE_TTL).features == {}
    assert read_features(store, "unknown", now).event_timestamp is None


def test_materialize_idempotent(
    feast_fixture: tuple["FeatureStore", fakeredis.FakeRedis, datetime],
    tmp_path: Path,
) -> None:
    from feast_repo.features import make_feature_view, user

    store, redis, now = feast_fixture
    store.materialize_incremental(end_date=now, feature_views=[VIEW_NAME])
    first = {key: redis.hgetall(key) for key in redis.scan_iter()}
    assert len(first) == 2

    store.apply([user, make_feature_view(tmp_path / "features.parquet")])
    assert store.get_feature_view(VIEW_NAME).most_recent_end_time == now
    store.materialize_incremental(end_date=now + timedelta(seconds=1), feature_views=[VIEW_NAME])
    assert {key: redis.hgetall(key) for key in redis.scan_iter()} == first


def test_features_api_returns_empty_when_store_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api import features_router

    def unavailable() -> "FeatureStore":
        raise OSError("Redis unavailable")

    monkeypatch.setattr(features_router, "get_store", unavailable)
    app = FastAPI()
    app.include_router(features_router.router)
    with TestClient(app) as client:
        response = client.get("/features/user_42")
        assert response.status_code == 200
        assert response.json() == {"user_id": "user_42", "features": {}, "event_timestamp": None}
