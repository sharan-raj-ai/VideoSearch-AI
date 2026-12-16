"""Shared test fixtures: an in-memory Qdrant and a deterministic fake AI provider."""

import hashlib
import math
import os
import tempfile
from collections.abc import Sequence

import pytest
from qdrant_client import QdrantClient

# Must be set before src.main is imported (it reads settings at import time).
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="videosearch-test-"))
os.environ.setdefault("GROQ_API_KEY", "")
os.environ.setdefault("JINA_API_KEY", "")

from src.ai_service import AIServiceError, QuotaExceededError  # noqa: E402
from src.config import Settings  # noqa: E402
from src.vector_db import VectorDB  # noqa: E402

DIM = 32


def _vector(seed: str) -> list[float]:
    """A stable pseudo-random unit vector for any string."""
    values = []
    counter = 0
    while len(values) < DIM:
        digest = hashlib.sha256(f"{seed}:{counter}".encode()).digest()
        values.extend((b / 127.5) - 1.0 for b in digest)
        counter += 1
    values = values[:DIM]
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


class FakeAI:
    """
    Deterministic stand-in for the real providers.

    Text vectors are random per exact string, so dense search only matches
    identical wording; keyword (BM25) search is what finds partial matches.
    Use `aliases` to make a query land on a specific passage's vector.
    """

    def __init__(self):
        self.aliases: dict[str, str] = {}
        self.image_labels: dict[str, str] = {}
        self.transcripts: list[dict] = []
        self.rerank_scores: dict[str, float] = {}
        self.fail_rerank = False
        self.calls: dict[str, int] = {"embed_texts": 0, "embed_images": 0, "transcribe": 0}
        self.descriptions: dict[float, str] = {}
        self.rewrites: dict[str, list[str]] = {}
        self.verify_reply: str | Exception = '{"verdicts": []}'
        self.calls.update({"describe_window": 0, "describe_windows": 0, "rewrite_query": 0, "verify": 0})

    def usage(self) -> dict[str, int]:
        return dict(self.calls)

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        self.calls["embed_texts"] += 1
        return [_vector(self.aliases.get(t, t)) for t in texts]

    def embed_images(self, image_paths: Sequence[str]) -> list[list[float]]:
        self.calls["embed_images"] += 1
        return [_vector(self.image_labels.get(p, p)) for p in image_paths]

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        if self.fail_rerank:
            raise AIServiceError("rerank unavailable")
        return [self.rerank_scores.get(d, 0.0) for d in documents]

    def transcribe(self, audio_path: str) -> list[dict]:
        self.calls["transcribe"] += 1
        return list(self.transcripts)

    def describe_window(self, frames: list[tuple[float, str]]) -> str:
        self.calls["describe_window"] += 1
        peak = frames[len(frames) // 2][0]
        return self.descriptions.get(peak, f"a test event at {peak:.1f}s")

    def describe_windows(self, windows_frames: list[list[tuple[float, str]]]) -> list[str | None]:
        self.calls["describe_windows"] += 1
        out: list[str | None] = []
        for frames in windows_frames:
            try:
                out.append(self.describe_window(frames))
            except QuotaExceededError:
                raise
            except AIServiceError:
                out.append(None)
        return out

    def rewrite_query(self, query: str) -> list[str]:
        self.calls["rewrite_query"] += 1
        return list(self.rewrites.get(query, []))

    def verify(self, question: str, sheets: list[str]) -> str:
        self.calls["verify"] += 1
        if isinstance(self.verify_reply, Exception):
            raise self.verify_reply
        return self.verify_reply


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        groq_api_key="test",
        jina_api_key="test",
        embedding_dimension=DIM,
        collection_name="test_moments",
        data_dir=tmp_path,
        embedding_batch_size=4,
    )


@pytest.fixture
def db(settings) -> VectorDB:
    return VectorDB(settings=settings, client=QdrantClient(":memory:"))


@pytest.fixture
def ai() -> FakeAI:
    return FakeAI()


@pytest.fixture
def vec():
    return _vector
