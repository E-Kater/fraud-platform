"""Чтение актуальных фич из Feast."""

import logging
from datetime import UTC, datetime
from functools import lru_cache
from typing import TYPE_CHECKING

from fastapi import APIRouter
from pydantic import BaseModel

from src.features.feast_schema import FEAST_REPO, FEATURE_REFERENCES, FEATURE_TTL, VIEW_NAME
from src.ml.common import FEATURE_NAMES

if TYPE_CHECKING:
    from feast import FeatureStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/features", tags=["features"])


class OnlineFeatures(BaseModel):
    user_id: str
    event_timestamp: datetime | None = None
    features: dict[str, int | float]


@lru_cache(maxsize=1)
def get_store() -> "FeatureStore":
    from feast import FeatureStore

    return FeatureStore(repo_path=str(FEAST_REPO))


def read_features(store: "FeatureStore", user_id: str, now: datetime) -> OnlineFeatures:
    result = store.get_online_features(
        features=FEATURE_REFERENCES, entity_rows=[{"user_id": user_id}]
    )
    values = result.to_dict(include_event_timestamps=True)
    features: dict[str, int | float] = {}
    timestamps: list[datetime] = []
    for name in FEATURE_NAMES:
        value: object = next(iter(values.get(name, [])), None)
        seconds: object = next(iter(values.get(f"{name}__ts", [])), None)
        if isinstance(value, (int, float)) and isinstance(seconds, int):
            timestamp = datetime.fromtimestamp(seconds, tz=UTC)
            if now - FEATURE_TTL < timestamp <= now:
                features[name] = value
                timestamps.append(timestamp)
    return OnlineFeatures(
        user_id=user_id,
        event_timestamp=min(timestamps, default=None),
        features=features,
    )


@router.get("/health")
def features_health() -> dict[str, bool]:
    feast_ready = redis_ready = False
    try:
        store = get_store()
    except Exception as exc:
        logger.info("Feast недоступен: %s", type(exc).__name__)
        return {"feast_ready": False, "redis_ready": False}

    try:
        store.get_feature_view(VIEW_NAME)
        feast_ready = True
    except Exception as exc:
        logger.info("Реестр Feast недоступен: %s", type(exc).__name__)

    try:
        from feast.infra.online_stores.redis import RedisOnlineStoreConfig
        from redis import Redis

        config = store.config.online_store
        if isinstance(config, RedisOnlineStoreConfig):
            with Redis.from_url(
                f"redis://{config.connection_string}", socket_connect_timeout=1, socket_timeout=1
            ) as client:
                redis_ready = bool(client.ping())
    except Exception as exc:
        logger.info("Redis Feast недоступен: %s", type(exc).__name__)
    return {"feast_ready": feast_ready, "redis_ready": redis_ready}


@router.get("/{user_id}")
def user_features(user_id: str) -> OnlineFeatures:
    try:
        return read_features(get_store(), user_id, datetime.now(UTC))
    except Exception as exc:
        logger.warning("Чтение фич Feast недоступно: %s", type(exc).__name__)
        return OnlineFeatures(user_id=user_id, features={})
