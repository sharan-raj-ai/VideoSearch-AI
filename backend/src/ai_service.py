"""
AI provider clients (free tiers only).

- Jina AI: one multimodal embedding model for frames *and* text, plus a reranker.
- Groq: Whisper transcription and (optional) vision captions.

Everything goes through `AIService`, so tests can swap in a fake with the same methods.
"""

import base64
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import httpx
from loguru import logger
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .config import Settings, get_settings

JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


class AIServiceError(Exception):
    """Raised when a provider call fails after retries."""


def _is_retryable(exc: BaseException) -> bool:
    """Retry network errors, rate limits (429) and provider 5xx errors, not bad requests."""
    if isinstance(exc, httpx.RequestError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


_retry = retry(
    retry=retry_if_exception(_is_retryable),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    reraise=True,
)


class AIProvider(Protocol):
    """The interface the pipeline depends on. Implemented by AIService and by test fakes."""

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]: ...

    def embed_images(self, image_paths: Sequence[str]) -> list[list[float]]: ...

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]: ...

    def transcribe(self, audio_path: str) -> list[dict]: ...

    def caption_image(self, image_path: str) -> str: ...


class AIService:
    """Real provider calls over HTTP."""

    def __init__(self, settings: Settings | None = None, client: httpx.Client | None = None):
        self.settings = settings or get_settings()
        self.http = client or httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0))

    # ---------- Jina ----------

    def _jina_headers(self) -> dict[str, str]:
        if not self.settings.jina_api_key:
            raise AIServiceError("JINA_API_KEY is not set (get a free key at https://jina.ai)")
        return {"Authorization": f"Bearer {self.settings.jina_api_key}"}

    @_retry
    def _embed(self, inputs: list[dict[str, str]], task: str) -> list[list[float]]:
        response = self.http.post(
            JINA_EMBED_URL,
            headers=self._jina_headers(),
            json={
                "model": self.settings.embedding_model,
                "task": task,
                "dimensions": self.settings.embedding_dimension,
                "normalized": True,
                "input": inputs,
            },
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda d: d.get("index", 0))
        return [d["embedding"] for d in data]

    def _embed_batched(self, inputs: list[dict[str, str]], task: str) -> list[list[float]]:
        size = self.settings.embedding_batch_size
        vectors: list[list[float]] = []
        for start in range(0, len(inputs), size):
            try:
                vectors.extend(self._embed(inputs[start : start + size], task))
            except httpx.HTTPError as exc:
                raise AIServiceError(f"Jina embedding failed: {exc}") from exc
        return vectors

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        clean = [t.strip() for t in texts]
        if any(not t for t in clean):
            raise AIServiceError("Cannot embed empty text")
        task = "retrieval.query" if is_query else "retrieval.passage"
        return self._embed_batched([{"text": t} for t in clean], task)

    def embed_images(self, image_paths: Sequence[str]) -> list[list[float]]:
        inputs = []
        for path in image_paths:
            encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
            inputs.append({"image": encoded})
        return self._embed_batched(inputs, "retrieval.passage")

    @_retry
    def _rerank_call(self, query: str, documents: list[str]) -> dict:
        response = self.http.post(
            JINA_RERANK_URL,
            headers=self._jina_headers(),
            json={
                "model": self.settings.rerank_model,
                "query": query,
                "documents": documents,
                "top_n": len(documents),
                "return_documents": False,
            },
        )
        response.raise_for_status()
        return response.json()

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        """Return one relevance score per document, in the original document order."""
        if not documents:
            return []
        try:
            body = self._rerank_call(query, list(documents))
        except httpx.HTTPError as exc:
            raise AIServiceError(f"Jina rerank failed: {exc}") from exc
        scores = [0.0] * len(documents)
        for item in body.get("results", []):
            scores[item["index"]] = float(item.get("relevance_score", item.get("score", 0.0)))
        return scores

    # ---------- Groq ----------

    def _groq_headers(self) -> dict[str, str]:
        if not self.settings.groq_api_key:
            raise AIServiceError("GROQ_API_KEY is not set (get a free key at https://console.groq.com)")
        return {"Authorization": f"Bearer {self.settings.groq_api_key}"}

    @_retry
    def _transcribe_call(self, audio_path: str) -> dict:
        path = Path(audio_path)
        with path.open("rb") as handle:
            response = self.http.post(
                GROQ_TRANSCRIBE_URL,
                headers=self._groq_headers(),
                files={"file": (path.name, handle, "audio/mpeg")},
                data={
                    "model": self.settings.transcription_model,
                    "response_format": "verbose_json",
                    "temperature": "0",
                },
            )
        response.raise_for_status()
        return response.json()

    def transcribe(self, audio_path: str) -> list[dict]:
        """Transcribe one audio file. Returns segments as {start, end, text}."""
        try:
            body = self._transcribe_call(audio_path)
        except httpx.HTTPError as exc:
            raise AIServiceError(f"Groq transcription failed: {exc}") from exc
        segments = []
        for seg in body.get("segments", []):
            text = seg.get("text", "").strip()
            if text:
                segments.append({"start": float(seg["start"]), "end": float(seg["end"]), "text": text})
        return segments

    @_retry
    def _caption_call(self, image_path: str) -> dict:
        encoded = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        response = self.http.post(
            GROQ_CHAT_URL,
            headers=self._groq_headers(),
            json={
                "model": self.settings.caption_model,
                "max_tokens": 120,
                "temperature": 0,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Describe this video frame in one or two sentences for search: "
                                    "main subjects, actions, setting, and any readable on-screen text."
                                ),
                            },
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
                        ],
                    }
                ],
            },
        )
        response.raise_for_status()
        return response.json()

    def caption_image(self, image_path: str) -> str:
        try:
            body = self._caption_call(image_path)
        except httpx.HTTPError as exc:
            raise AIServiceError(f"Groq caption failed: {exc}") from exc
        return body["choices"][0]["message"]["content"].strip()


_service: AIService | None = None


def get_ai_service() -> AIService:
    global _service
    if _service is None:
        _service = AIService()
        logger.info(
            "AI service ready (embeddings: {}, reranker: {}, ASR: {})",
            _service.settings.embedding_model,
            _service.settings.rerank_model,
            _service.settings.transcription_model,
        )
    return _service
