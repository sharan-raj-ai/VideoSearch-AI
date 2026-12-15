"""
Qdrant storage for searchable video moments.

One collection, one point per moment:
- visual moments (a kept frame): dense image vector, plus caption text if captions are on
- audio moments (a transcript segment): dense text vector + BM25 sparse vector

Frames and text share one vector space (multimodal embedding model), so a single
query vector searches both.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.http import models

from .config import Settings, get_settings
from .sparse import encode_document

DENSE = "dense"
SPARSE = "bm25"


class VectorDBError(Exception):
    """Raised when a Qdrant operation fails."""


@dataclass
class Moment:
    """One searchable point in a video."""

    video_id: str
    type: str  # "visual" or "audio"
    timestamp: float
    embedding: list[float]
    end: float | None = None
    text: str | None = None  # transcript text or frame caption
    thumbnail: str | None = None  # thumbnail file name
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_point(self) -> models.PointStruct:
        vectors: dict[str, Any] = {DENSE: self.embedding}
        if self.text:
            indices, values = encode_document(self.text)
            if indices:
                vectors[SPARSE] = models.SparseVector(indices=indices, values=values)
        payload = {
            "video_id": self.video_id,
            "type": self.type,
            "timestamp": self.timestamp,
            "end": self.end,
            "text": self.text,
            "thumbnail": self.thumbnail,
        }
        return models.PointStruct(id=self.id, vector=vectors, payload=payload)


class VectorDB:
    def __init__(self, settings: Settings | None = None, client: QdrantClient | None = None):
        self.settings = settings or get_settings()
        self.collection = self.settings.collection_name
        try:
            self.client = client or QdrantClient(url=self.settings.qdrant_url, timeout=60)
            self._ensure_collection()
        except Exception as exc:  # connection or schema errors
            raise VectorDBError(f"Qdrant unavailable at {self.settings.qdrant_url}: {exc}") from exc

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=self.settings.embedding_dimension, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for name in ("video_id", "type"):
            self.client.create_payload_index(
                self.collection, field_name=name, field_schema=models.PayloadSchemaType.KEYWORD
            )
        logger.info("Created Qdrant collection {}", self.collection)

    def upsert(self, moments: Sequence[Moment]) -> None:
        if not moments:
            return
        try:
            self.client.upsert(self.collection, points=[m.to_point() for m in moments], wait=True)
        except Exception as exc:
            raise VectorDBError(f"Upsert failed: {exc}") from exc

    @staticmethod
    def _video_filter(video_id: str) -> models.Filter:
        return models.Filter(must=[models.FieldCondition(key="video_id", match=models.MatchValue(value=video_id))])

    def candidates(
        self,
        video_id: str,
        dense_query: list[float],
        sparse_query: models.SparseVector | None,
        limit: int,
        hybrid: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Retrieve candidate moments for one video.

        hybrid=True: dense and BM25 results fused server-side with RRF.
        hybrid=False: dense similarity only (baseline for evaluation).
        """
        flt = self._video_filter(video_id)
        try:
            if hybrid and sparse_query is not None and sparse_query.indices:
                result = self.client.query_points(
                    self.collection,
                    prefetch=[
                        models.Prefetch(query=dense_query, using=DENSE, filter=flt, limit=limit),
                        # With a filter, Qdrant server may full-scan and return non-matching points at
                        # score 0; those would still earn RRF credit, so drop them.
                        models.Prefetch(
                            query=sparse_query, using=SPARSE, filter=flt, limit=limit, score_threshold=1e-6
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=limit,
                    with_payload=True,
                )
            else:
                result = self.client.query_points(
                    self.collection,
                    query=dense_query,
                    using=DENSE,
                    query_filter=flt,
                    limit=limit,
                    with_payload=True,
                )
        except Exception as exc:
            raise VectorDBError(f"Search failed: {exc}") from exc
        return [{"id": str(p.id), "score": float(p.score), **(p.payload or {})} for p in result.points]

    def count(self, video_id: str) -> int:
        return self.client.count(self.collection, count_filter=self._video_filter(video_id), exact=True).count

    def delete_video(self, video_id: str) -> int:
        removed = self.count(video_id)
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=self._video_filter(video_id)))
        return removed

    def health_check(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False


_db: VectorDB | None = None


def get_vector_db() -> VectorDB:
    global _db
    if _db is None:
        _db = VectorDB()
    return _db
