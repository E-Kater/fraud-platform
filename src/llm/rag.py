"""Индексация учебных правил и инцидентов в Qdrant."""

import logging
import os
from functools import lru_cache
from typing import TYPE_CHECKING, TypedDict
from uuid import NAMESPACE_URL, uuid5

from src.llm.knowledge import Incident, Rule, incidents, rules

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

COLLECTION = "fraud_knowledge"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
logger = logging.getLogger(__name__)


class SearchHit(TypedDict):
    id: str
    score: float


class KnowledgeUnavailableError(RuntimeError):
    """Коллекция Qdrant ещё не проиндексирована."""


def qdrant_url() -> str:
    return os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/")


@lru_cache(maxsize=4)
def get_client(url: str) -> "QdrantClient":
    from qdrant_client import QdrantClient

    return QdrantClient(url=url, timeout=3, check_compatibility=False)


def index_knowledge(client: "QdrantClient") -> int:
    from qdrant_client import models

    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
        )
    knowledge: list[Rule | Incident] = [*rules(), *incidents()]
    client.upload_collection(
        collection_name=COLLECTION,
        vectors=[
            models.Document(text=item.document(), model=EMBEDDING_MODEL) for item in knowledge
        ],
        payload=[{"id": item.id, "text": item.document()} for item in knowledge],
        ids=[str(uuid5(NAMESPACE_URL, f"{COLLECTION}:{item.id}")) for item in knowledge],
        wait=True,
    )
    logger.info("В Qdrant проиндексировано документов: %d", len(knowledge))
    return len(knowledge)


def retrieve(query: str, k: int = 5) -> list[SearchHit]:
    from qdrant_client import models

    if not 1 <= k <= 50:
        raise ValueError("k должен быть от 1 до 50")
    client = get_client(qdrant_url())
    if not client.collection_exists(COLLECTION):
        raise KnowledgeUnavailableError(COLLECTION)
    hits: list[SearchHit] = []
    for point in client.query_points(
        collection_name=COLLECTION,
        query=models.Document(text=query, model=EMBEDDING_MODEL),
        limit=k,
        with_payload=["id"],
    ).points:
        item_id = (point.payload or {}).get("id")
        if isinstance(item_id, str):
            hits.append({"id": item_id, "score": point.score})
    return hits


def main() -> None:
    from dotenv import load_dotenv

    from src.ml.common import PROJECT_ROOT

    load_dotenv(PROJECT_ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    index_knowledge(get_client(qdrant_url()))


if __name__ == "__main__":
    main()
