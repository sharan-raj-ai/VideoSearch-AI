"""
AI provider clients (free tiers only).

- Jina AI: one multimodal embedding model for frames *and* text, plus a reranker.
- Groq: Whisper transcription and chat/vision calls (rate limited client-side).

Everything goes through `AIService`, so tests can swap in a fake with the same methods.
"""

import base64
import json
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import httpx
from loguru import logger
from tenacity import Retrying, retry_if_exception, stop_after_attempt, stop_after_delay, wait_exponential

from .config import Settings, get_settings
from .contact_sheet import make_batch_grid, stack_sheets
from .ratelimit import LimiterBusy, RateLimiter

JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


GROQ_QUOTA_MESSAGE = "Groq daily limit reached, try again tomorrow or use another key"
JINA_QUOTA_MESSAGE = "Jina free token balance used up, create a new free key at https://jina.ai"


THINK_BLOCK = re.compile(r"<think>.*?</think>|<think>.*\Z", re.DOTALL)


def strip_reasoning(text: str) -> str:
    """Remove `<think>...</think>` blocks (and an unterminated trailing one) that Qwen3-style models emit."""
    return THINK_BLOCK.sub("", text).strip()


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


MAX_RETRY_AFTER = 65.0


def _retry_after_wait(fallback):
    """A tenacity wait: honour a numeric `retry-after` on a 429 (plus 1 s, capped), else use `fallback`."""

    def wait(retry_state) -> float:
        outcome = getattr(retry_state, "outcome", None)
        exc = outcome.exception() if outcome is not None else None
        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
            raw = exc.response.headers.get("retry-after")
            try:
                seconds = float(raw) if raw is not None else None
            except ValueError:
                seconds = None
            if seconds is not None and seconds >= 0:
                return min(seconds + 1.0, MAX_RETRY_AFTER)
        return fallback(retry_state)

    return wait


def _make_retrying(fast: bool) -> Retrying:
    """Background jobs retry patiently (8 attempts, honouring retry-after); the API gives up in under 5 s."""
    if fast:
        return Retrying(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(2) | stop_after_delay(5),
            wait=wait_exponential(multiplier=1, min=1, max=4),
            reraise=True,
        )
    return Retrying(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(8),
        wait=_retry_after_wait(wait_exponential(multiplier=2, min=2, max=60)),
        reraise=True,
    )


DESCRIBE_PROMPT = (
    "These images are consecutive frames from a video clip, in time order. Describe what happens in "
    "one or two plain sentences: who or what is visible, what they do, and any change such as a door "
    "opening, an object being moved, a person entering or leaving. Mention visible text. "
    "If someone touches, covers, moves or grabs the camera itself, or the view is blocked, shaken "
    "or goes dark, say so explicitly. "
    "Do not guess beyond what is visible. Answer with the description only."
)

BATCH_DESCRIBE_PROMPT = (
    "The image is a grid. Each row shows one event: up to 3 consecutive frames from a video clip, in time "
    "order from left to right, each labelled with its time in seconds. Row N shows event N. For each row "
    "describe what happens in one or two plain sentences: who or what is visible, what they do, and any "
    "change such as a door opening, an object being moved, a person entering or leaving. Mention visible text. "
    "If someone touches, covers, moves or grabs the camera itself, or the view is blocked, shaken "
    "or goes dark, say so explicitly. Do not guess beyond what is visible. There are {count} rows. "
    'Answer only with JSON: {{"events": [{{"row": 1, "description": "..."}}, ...]}}.'
)

REWRITE_PROMPT = (
    "A user searches their own video footage for an event. Rewrite the search query as 2 or 3 short "
    "visual paraphrases that describe what a camera would literally show (people, objects, actions), "
    "using different wording than the original. Answer only with JSON: "
    '{{"queries": ["...", "..."]}}.\n\nQuery: {query}'
)

VERIFY_PROMPT = (
    "You check whether video footage shows an event. The image stacks one contact sheet per candidate "
    'time window from top to bottom; each sheet is stamped "Candidate N". Candidates are numbered 1..n in '
    "that order. Each frame is labelled with its time in "
    "seconds since the start of the video (for example 65.5s). Question: {question}\n\n"
    "For each candidate decide whether the event happens in its frames. Set match to true only when the "
    "event itself is clearly visible in the frames; a similar scene without the event is false, and do "
    "not assume what happens between frames. Set match to false when you are unsure. Answer only with JSON: "
    '{{"verdicts": [{{"candidate": 1, "match": true, "timestamp": 65.5, "explanation": "..."}}]}}. '
    "`timestamp` must be the label value, in seconds, of the frame where the event happens. "
    "`timestamp` must be null when match is false."
)

USAGE_KEYS = ("groq_vision", "groq_text", "groq_whisper", "jina_embed_inputs", "jina_rerank", "jina_tokens")


def _parse_events(raw: str, count: int) -> dict[int, str]:
    """Map 0-based row index -> description from the batch reply; unusable or empty rows are left out."""
    text = strip_reasoning(raw).strip()
    data = None
    for candidate in (text, text[text.find("{") : text.rfind("}") + 1] if "{" in text else ""):
        try:
            data = json.loads(candidate)
            break
        except ValueError:
            continue
    items = data.get("events") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return {}
    found: dict[int, str] = {}
    for position, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        row = item.get("row", position + 1)
        try:
            index = int(row) - 1
        except (TypeError, ValueError):
            continue
        description = item.get("description")
        if 0 <= index < count and isinstance(description, str) and description.strip():
            found.setdefault(index, description.strip())
    return found


class AIProvider(Protocol):
    """The interface the pipeline depends on. Implemented by AIService and by test fakes."""

    def embed_texts(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]: ...

    def embed_images(self, image_paths: Sequence[str]) -> list[list[float]]: ...

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]: ...

    def transcribe(self, audio_path: str) -> list[dict]: ...

    def describe_window(self, frames: list[tuple[float, str]]) -> str: ...

    def describe_windows(self, windows_frames: list[list[tuple[float, str]]]) -> list[str | None]: ...

    def rewrite_query(self, query: str) -> list[str]: ...

    def verify(self, question: str, sheets: list[str]) -> str: ...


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

    def _chat_extras(self, max_tokens: int, vision: bool) -> dict:
        """max_tokens, plus reasoning_format/effort on vision-model calls only (the text model may reject them)."""
        extras: dict = {"max_tokens": max_tokens}
        fmt = self.settings.reasoning_format_value
        if vision and fmt:
            extras["reasoning_format"] = fmt
        effort = self.settings.reasoning_effort_value
        if vision and effort:
            extras["reasoning_effort"] = effort
        return extras

    @staticmethod
    def _image_part(path: str) -> dict:
        return AIService._image_part_bytes(Path(path).read_bytes())

    @staticmethod
    def _image_part_bytes(data: bytes) -> dict:
        encoded = base64.b64encode(data).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}

    def _chat_content(self, payload: dict, counter: str) -> str:
        return self._chat_reply(payload, counter)[0]

    def _chat_content_retry(self, payload: dict, counter: str, retry_tokens: int) -> str:
        """Like `_chat_content`, but one retry with a bigger budget if the reply is empty or cut off."""
        text, finish = self._chat_reply(payload, counter)
        if text and finish != "length":
            return text
        logger.warning(
            "Vision reply empty or truncated (finish_reason={}); retrying with max_tokens={}", finish, retry_tokens
        )
        text, _ = self._chat_reply({**payload, "max_tokens": retry_tokens}, counter)
        return text

    def _chat_reply(self, payload: dict, counter: str) -> tuple[str, str | None]:
        """The reply text (reasoning stripped) and the choice's finish_reason."""
        try:
            body = self._chat(payload, counter)
        except httpx.HTTPError as exc:
            raise AIServiceError(f"Groq chat failed: {exc}") from exc
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AIServiceError("Groq chat returned an unexpected response") from exc
        finish = body["choices"][0].get("finish_reason")
        return (strip_reasoning(content) if isinstance(content, str) else ""), finish

    def describe_window(self, frames: list[tuple[float, str]]) -> str:
        """Describe an event window from up to 3 `(time, image_path)` frames."""
        if not frames[:3]:
            raise AIServiceError("No frames to describe")
        text = self.describe_windows([frames])[0]
        if not text:
            raise AIServiceError("Groq vision returned an empty description")
        return text

    def describe_windows(self, windows_frames: list[list[tuple[float, str]]]) -> list[str | None]:
        """Describe several windows in ONE vision call over ONE image (a row of up to 3 frames per window).

        A window with no frames, or whose row the model skipped or left empty, gets None. If the call
        fails with an AIServiceError every entry is None; QuotaExceededError propagates.
        """
        count = len(windows_frames)
        results: list[str | None] = [None] * count
        rows = [frames[:3] for frames in windows_frames]
        sent = [i for i, row in enumerate(rows) if row]
        if not sent:
            return results
        try:
            grid = make_batch_grid([rows[i] for i in sent])
        except (OSError, ValueError) as exc:
            logger.warning("Could not build the describe grid: {}", exc)
            return results
        parts: list[dict] = [
            {"type": "text", "text": BATCH_DESCRIBE_PROMPT.format(count=len(sent))},
            self._image_part_bytes(grid),
        ]
        payload = {
            "model": self.settings.groq_vision_model,
            "messages": [{"role": "user", "content": parts}],
            "response_format": {"type": "json_object"},
            "temperature": 0,
            **self._chat_extras(400 * len(sent), vision=True),
        }
        try:
            raw = self._chat_content_retry(payload, "groq_vision", min(1200 * len(sent), 4000))
        except QuotaExceededError:
            raise
        except AIServiceError as exc:
            logger.warning("Batch describe failed for {} windows: {}", len(sent), exc)
            return results
        for row, text in _parse_events(raw, len(sent)).items():
            results[sent[row]] = text
        return results

    def rewrite_query(self, query: str) -> list[str]:
        """2-3 visual paraphrases of the query; `[]` if the model fails (quota errors propagate)."""
        payload = {
            "model": self.settings.groq_text_model,
            "messages": [{"role": "user", "content": REWRITE_PROMPT.format(query=query)}],
            "response_format": {"type": "json_object"},
            "temperature": 0.3,
            **self._chat_extras(400, vision=False),
        }
        try:
            data = json.loads(self._chat_content(payload, "groq_text"))
            items = data["queries"]
            if not isinstance(items, list):
                raise TypeError("queries is not a list")
        except QuotaExceededError:
            raise
        except (AIServiceError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Query rewrite failed, using the original query only: {}", exc)
            return []
        original = query.strip()
        result: list[str] = []
        for item in items:
            if not isinstance(item, str):
                continue
            text = item.strip()
            if text and text != original and text not in result:
                result.append(text)
        return result[:3]

    def verify(self, question: str, sheets: list[str]) -> str:
        """One vision call over all contact sheets; returns the raw reply for the caller to parse."""
        try:
            stacked = stack_sheets(list(sheets))
        except (OSError, ValueError) as exc:
            raise AIServiceError(f"Could not combine the contact sheets: {exc}") from exc
        parts: list[dict] = [
            {"type": "text", "text": VERIFY_PROMPT.format(question=question)},
            self._image_part_bytes(stacked),
        ]
        payload = {
            "model": self.settings.groq_vision_model,
            "messages": [{"role": "user", "content": parts}],
            "response_format": {"type": "json_object"},
            "temperature": 0,
            **self._chat_extras(800, vision=True),
        }
        return self._chat_content_retry(payload, "groq_vision", 1600)


_service: AIService | None = None


def get_ai_service() -> AIService:
    global _service
    if _service is None:
        settings = get_settings()
        _service = AIService(settings, fast_retry=True, groq_rpm=settings.groq_search_rpm)
        logger.info(
            "AI service ready (embeddings: {}, reranker: {}, ASR: {})",
            _service.settings.embedding_model,
            _service.settings.rerank_model,
            _service.settings.transcription_model,
        )
    return _service
