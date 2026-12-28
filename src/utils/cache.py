"""Optional Redis cache for complete answers. Without Redis the app simply works uncached."""

from __future__ import annotations

import hashlib
import json
import time

import redis

from src.utils.config import CACHE_TTL, REDIS_URL
from src.utils.logger import setup_logger

logger = setup_logger("cache")

_RETRY_AFTER = 60.0


class AnswerCache:
    def __init__(self, url: str = REDIS_URL, ttl: int = CACHE_TTL):
        self.ttl = ttl
        self._client = redis.from_url(url, decode_responses=True, socket_connect_timeout=1, socket_timeout=2)
        self._down_until = 0.0

    @staticmethod
    def key(*parts) -> str:
        """The key covers everything that affects the answer (question, model, index size...)."""
        raw = json.dumps(parts, ensure_ascii=False, sort_keys=True)
        return f"raglex:v2:{hashlib.sha256(raw.encode()).hexdigest()}"

    def _call(self, func):
        if time.monotonic() < self._down_until:
            return None
        try:
            return func()
        except redis.RedisError as exc:
            logger.warning("Redis unavailable (%s), caching paused for %ds", type(exc).__name__, _RETRY_AFTER)
            self._down_until = time.monotonic() + _RETRY_AFTER
            return None

    def get(self, key: str) -> dict | None:
        raw = self._call(lambda: self._client.get(key))
        return json.loads(raw) if raw else None

    def set(self, key: str, value: dict) -> None:
        self._call(lambda: self._client.setex(key, self.ttl, json.dumps(value, ensure_ascii=False)))
