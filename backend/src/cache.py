"""Answer cache: repeat questions about a video are served without new AI calls."""

import hashlib
import json
from typing import Any

import redis
from loguru import logger


class AnswerCache:
    """Redis-backed cache of search answers. Any Redis failure degrades to "no cache"."""

    def __init__(self, conn: redis.Redis):
        self.redis = conn

    @staticmethod
    def _prefix(video_id: str) -> str:
        return f"answer:{video_id}:"

    def _key(self, video_id: str, mode: str, top_k: int, query: str) -> str:
        digest = hashlib.sha1(" ".join(query.lower().split()).encode()).hexdigest()
        return f"{self._prefix(video_id)}{mode}:{top_k}:{digest}"

    def get(self, video_id: str, mode: str, top_k: int, query: str) -> dict[str, Any] | None:
        try:
            raw = self.redis.get(self._key(video_id, mode, top_k, query))
            return json.loads(raw) if raw else None
        except (redis.RedisError, ValueError) as exc:
            logger.warning("Answer cache read failed: {}", exc)
            return None

    def put(self, video_id: str, mode: str, top_k: int, query: str, value: dict[str, Any], ttl: int) -> None:
        if ttl <= 0:
            return
        try:
            self.redis.set(self._key(video_id, mode, top_k, query), json.dumps(value), ex=ttl)
        except redis.RedisError as exc:
            logger.warning("Answer cache write failed: {}", exc)

    def drop_video(self, video_id: str) -> None:
        try:
            keys = list(self.redis.scan_iter(match=f"{self._prefix(video_id)}*"))
            if keys:
                self.redis.delete(*keys)
        except redis.RedisError as exc:
            logger.warning("Answer cache drop failed: {}", exc)
