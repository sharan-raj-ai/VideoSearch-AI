"""
AI provider clients (free tiers only).

- Jina AI: one multimodal embedding model for frames *and* text, plus a reranker.
- Groq: Whisper transcription and chat/vision calls (rate limited client-side).

Everything goes through `AIService`, so tests can swap in a fake with the same methods.
"""

import base64
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import httpx
from loguru import logger
from tenacity import Retrying, retry_if_exception, stop_after_attempt, stop_after_delay, wait_exponential

from .config import Settings, get_settings
from .ratelimit import LimiterBusy, RateLimiter

JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


GROQ_QUOTA_MESSAGE = "Groq daily limit reached, try again tomorrow or use another key"
JINA_QUOTA_MESSAGE = "Jina free token balance used up, create a new free key at https://jina.ai"


class AIServiceError(Exception):
    """Raised when a provider call fails after retries."""


class RateLimitBusy(AIServiceError):
    """The client-side Groq rate limit has no free slot soon enough (fast mode only)."""


FAST_LIMITER_MAX_WAIT = 2.0


class QuotaExceededError(AIServiceError):
    """A free-tier quota is used up; retrying will not help."""


def _groq_error_message(response: httpx.Response) -> str:
    try:
        error = response.json().get("error", {})
        return str(error.get("message", "")) if isinstance(error, dict) else str(error)
    except (ValueError, AttributeError):
        return response.text


def _raise_if_groq_quota(response: httpx.Response) -> None:
    if response.status_code == 429 and "per day" in _groq_error_message(response).lower():
        raise QuotaExceededError(GROQ_QUOTA_MESSAGE)


def _raise_if_jina_quota(response: httpx.Response) -> None:
    if response.status_code == 402 or (response.status_code == 403 and "balance" in response.text.lower()):
        raise QuotaExceededError(JINA_QUOTA_MESSAGE)


def _is_retryable(exc: BaseException) -> bool:
    """Retry network errors, rate limits (429) and provider 5xx errors, not bad requests."""
    if isinstance(exc, httpx.RequestError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


def _make_retrying(fast: bool) -> Retrying:
    """Background jobs retry patiently (5 attempts, up to 60 s waits); the API gives up in under 5 s."""
    if fast:
        return Retrying(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(2) | stop_after_delay(5),
            wait=wait_exponential(multiplier=1, min=1, max=4),
            reraise=True,
        )
    return Retrying(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        reraise=True,
    )


USAGE_KEYS = ("groq_vision", "groq_text", "groq_whisper", "jina_embed_inputs", "jina_rerank", "jina_tokens")


class AIProvider(Protocol):
    """The interface the pipeline depends on. Implemented by AIService and by test fakes."""

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]: ...

    def embed_images(self, image_paths: Sequence[str]) -> list[list[float]]: ...

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]: ...

    def transcribe(self, audio_path: str) -> list[dict]: ...


class AIService:
    """Real provider calls over HTTP."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
        *,
        groq_rpm: int = 0,
        fast_retry: bool = False,
    ):
        self.settings = settings or get_settings()
        timeout = httpx.Timeout(10.0, connect=5.0) if fast_retry else httpx.Timeout(120.0, connect=10.0)
        self.http = client or httpx.Client(timeout=timeout)
        self._groq_max_wait = FAST_LIMITER_MAX_WAIT if fast_retry else None
        self._retrying = _make_retrying(fast_retry)
        self._groq_limiter = RateLimiter(groq_rpm)
        self._usage = dict.fromkeys(USAGE_KEYS, 0)
        self._usage_lock = threading.Lock()

    def usage(self) -> dict[str, int]:
        """A copy of the provider call counters."""
        with self._usage_lock:
            return dict(self._usage)

    def _acquire_groq(self) -> None:
        try:
            self._groq_limiter.acquire(self._groq_max_wait)
        except LimiterBusy as exc:
            raise RateLimitBusy(str(exc)) from exc

    def _count(self, key: str, amount: int = 1) -> None:
        with self._usage_lock:
            self._usage[key] += amount

    # ---------- Jina ----------

    def _jina_headers(self) -> dict[str, str]:
        if not self.settings.jina_api_key:
            raise AIServiceError("JINA_API_KEY is not set (get a free key at https://jina.ai)")
        return {"Authorization": f"Bearer {self.settings.jina_api_key}"}

    def _embed(self, inputs: list[dict[str, str]], task: str) -> list[list[float]]:
        return self._retrying(self._embed_once, inputs, task)

    def _embed_once(self, inputs: list[dict[str, str]], task: str) -> list[list[float]]:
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
        _raise_if_jina_quota(response)
        response.raise_for_status()
        body = response.json()
        self._count("jina_embed_inputs", len(inputs))
        self._count("jina_tokens", int((body.get("usage") or {}).get("total_tokens", 0)))
        data = sorted(body["data"], key=lambda d: d.get("index", 0))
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

    def _rerank_call(self, query: str, documents: list[str]) -> dict:
        return self._retrying(self._rerank_once, query, documents)

    def _rerank_once(self, query: str, documents: list[str]) -> dict:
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
        _raise_if_jina_quota(response)
        response.raise_for_status()
        body = response.json()
        self._count("jina_rerank")
        self._count("jina_tokens", int((body.get("usage") or {}).get("total_tokens", 0)))
        return body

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

    def _transcribe_call(self, audio_path: str) -> dict:
        return self._retrying(self._transcribe_once, audio_path)

    def _transcribe_once(self, audio_path: str) -> dict:
        self._acquire_groq()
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
        _raise_if_groq_quota(response)
        response.raise_for_status()
        self._count("groq_whisper")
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

    def _chat(self, payload: dict, counter: str) -> dict:
        """POST a chat-completions payload to Groq; `counter` is "groq_vision" or "groq_text"."""
        return self._retrying(self._chat_once, payload, counter)

    def _chat_once(self, payload: dict, counter: str) -> dict:
        self._acquire_groq()
        response = self.http.post(GROQ_CHAT_URL, headers=self._groq_headers(), json=payload)
        _raise_if_groq_quota(response)
        response.raise_for_status()
        self._count(counter)
        return response.json()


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
