"""Применение определения Feast и инкрементальная загрузка в Redis."""

import logging
from datetime import UTC, datetime

import pyarrow.parquet as pq
from feast import FeatureStore

from feast_repo.features import user, user_transaction_features
from src.features.feast_schema import FEAST_PARQUET, FEAST_REPO, FEATURE_TTL, VIEW_NAME

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not FEAST_PARQUET.is_file():
        logger.error("Parquet не найден. Выполните scripts/export_feast.py")
        raise SystemExit(1)
    (FEAST_REPO / "data").mkdir(parents=True, exist_ok=True)
    store = FeatureStore(repo_path=str(FEAST_REPO))
    store.apply([user, user_transaction_features])
    end = datetime.now(UTC)
    start = store.get_feature_view(VIEW_NAME).most_recent_end_time or end - FEATURE_TTL
    store.materialize_incremental(end_date=end, feature_views=[VIEW_NAME])
    entities = pq.read_table(
        FEAST_PARQUET,
        columns=["user_id"],
        filters=[("event_timestamp", ">=", start), ("event_timestamp", "<=", end)],
    )
    user_count = len(entities["user_id"].unique())
    logger.info(
        "Материализация %s завершена. Пользователей в интервале: %d | фич на пользователя: %d",
        VIEW_NAME,
        user_count,
        len(user_transaction_features.features),
    )


if __name__ == "__main__":
    main()
