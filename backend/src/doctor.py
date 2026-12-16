"""
Model check: `uv run python -m src.doctor` (add `--list-models` to list Groq models).

Verifies the Groq and Jina keys and models work before indexing anything.
Exits with code 1 if any check fails. Never prints API keys.
"""

import argparse
import base64
import io
import json
import sys
from dataclasses import dataclass

import httpx
from PIL import Image, ImageDraw

from .ai_service import GROQ_CHAT_URL, JINA_EMBED_URL, JINA_RERANK_URL, AIService, AIServiceError, strip_reasoning
from .config import Settings, get_settings

GROQ_MODELS_URL = GROQ_CHAT_URL.removesuffix("/chat/completions") + "/models"
VISION_HINTS = ("vision", "scout", "maverick", "qwen", "llava", "gemma", "vl")
VISION_NAME = "Groq vision (3 images, JSON)"
TEXT_CALL_NAME = "Groq text model call"


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


def _test_images() -> list[str]:
    """Three 1280x720 JPEGs (red 1, green 2, blue 3) as base64 data URLs."""
    urls = []
    for digit, colour in (("1", (220, 0, 0)), ("2", (0, 180, 0)), ("3", (0, 0, 220))):
        img = Image.new("RGB", (1280, 720), colour)
        draw = ImageDraw.Draw(img)
        x, y, s = 560, 160, 12  # a big digit drawn from rectangles (no font dependency)
        segs = {
            "1": [(2, 0, 3, 8)],
            "2": [(0, 0, 4, 1), (3, 1, 4, 4), (0, 4, 4, 5), (0, 5, 1, 8), (0, 7, 4, 8)],
            "3": [(0, 0, 4, 1), (3, 0, 4, 8), (0, 4, 4, 5), (0, 7, 4, 8)],
        }[digit]
        for x0, y0, x1, y1 in segs:
            draw.rectangle((x + x0 * s * 2, y + y0 * s * 2, x + x1 * s * 2, y + y1 * s * 2), fill=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=70)
        urls.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
    return urls


def _error_detail(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"])
    except Exception:  # noqa: BLE001 - any malformed body falls back to raw text
        return response.text[:200]


def list_models(settings: Settings, http: httpx.Client) -> list[str]:
    """Ids of all active Groq models."""
    headers = AIService(settings, http)._groq_headers()
    response = http.get(GROQ_MODELS_URL, headers=headers)
    response.raise_for_status()
    return sorted(m["id"] for m in response.json()["data"] if m.get("active", True))


def _check_vision(settings: Settings, http: httpx.Client, headers: dict, model_ids: list[str]) -> CheckResult:
    candidates = [m for m in model_ids if any(h in m.lower() for h in VISION_HINTS)]
    hint = f" Candidates to try: {', '.join(candidates) or 'none found'}"
    model = settings.groq_vision_model
    if not model:
        return CheckResult(VISION_NAME, False, "GROQ_VISION_MODEL is not set." + hint)
    content: list[dict] = [
        {"type": "text", "text": 'Name the background colour of each image, in order. Reply as JSON: {"colors": [...]}'}
    ]
    content += [{"type": "image_url", "image_url": {"url": url}} for url in _test_images()]
    response = http.post(
        GROQ_CHAT_URL,
        headers=headers,
        json={
            "model": model,
            "temperature": 0,
            "max_tokens": 400,
            **({"reasoning_format": fmt} if (fmt := settings.reasoning_format_value) else {}),
            **({"reasoning_effort": eff} if (eff := settings.reasoning_effort_value) else {}),
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": content}],
        },
    )
    if response.status_code != 200:
        if response.status_code == 400:
            hint += " If it rejects reasoning_effort, set GROQ_VISION_REASONING_EFFORT=omit."
        return CheckResult(
            VISION_NAME, False, f"{model}: HTTP {response.status_code}: {_error_detail(response)}." + hint
        )
    try:
        reply = response.json()["choices"][0]["message"]["content"]
        json.loads(reply)
    except (ValueError, KeyError, IndexError, TypeError):
        return CheckResult(VISION_NAME, False, f"{model}: reply was not valid JSON." + hint)
    return CheckResult(VISION_NAME, True, f"{model} accepted 3 images and returned JSON")


def _check_text_call(settings: Settings, http: httpx.Client, headers: dict) -> CheckResult:
    """One tiny chat call to the text model, without reasoning_format (as the query rewrite sends it)."""
    model = settings.groq_text_model
    response = http.post(
        GROQ_CHAT_URL,
        headers=headers,
        json={
            "model": model,
            "temperature": 0,
            "max_tokens": 400,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": 'Reply with this JSON only: {"ok": true}'}],
        },
    )
    if response.status_code != 200:
        return CheckResult(TEXT_CALL_NAME, False, f"{model}: HTTP {response.status_code}: {_error_detail(response)}")
    try:
        choice = response.json()["choices"][0]
        content = choice["message"]["content"]
        content = strip_reasoning(content).strip() if isinstance(content, str) else ""
        finished = choice.get("finish_reason")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return CheckResult(TEXT_CALL_NAME, False, f"{model}: unexpected response shape")
    if not content or finished == "length":
        return CheckResult(
            TEXT_CALL_NAME, False, f"{model}: the reply was empty or cut off (raise max_tokens or pick another model)"
        )
    return CheckResult(TEXT_CALL_NAME, True, f"{model} replied")


def _check_jina(settings: Settings, http: httpx.Client) -> list[CheckResult]:
    if not settings.jina_api_key:
        return [CheckResult("Jina key", False, "JINA_API_KEY is not set (get a free key at https://jina.ai)")]
    headers = {"Authorization": f"Bearer {settings.jina_api_key}"}
    calls = [
        (
            "Jina embedding",
            JINA_EMBED_URL,
            {
                "model": settings.embedding_model,
                "task": "retrieval.query",
                "dimensions": settings.embedding_dimension,
                "input": [{"text": "hello"}],
            },
        ),
        (
            "Jina rerank",
            JINA_RERANK_URL,
            {"model": settings.rerank_model, "query": "hello", "documents": ["hello", "world"]},
        ),
    ]
    results = []
    for name, url, body in calls:
        try:
            response = http.post(url, headers=headers, json=body)
        except httpx.HTTPError as exc:
            results.append(CheckResult(name, False, str(exc)))
            continue
        ok = response.status_code == 200
        results.append(CheckResult(name, ok, "OK" if ok else f"HTTP {response.status_code}: {_error_detail(response)}"))
    return results


def check_models(settings: Settings, http: httpx.Client) -> list[CheckResult]:
    results: list[CheckResult] = []
    try:
        headers = AIService(settings, http)._groq_headers()
    except AIServiceError:
        results.append(
            CheckResult("Groq key", False, "GROQ_API_KEY is not set (get a free key at https://console.groq.com)")
        )
    else:
        try:
            response = http.get(GROQ_MODELS_URL, headers=headers)
        except httpx.HTTPError as exc:
            results.append(CheckResult("Groq key", False, str(exc)))
        else:
            if response.status_code != 200:
                results.append(
                    CheckResult("Groq key", False, f"HTTP {response.status_code}: {_error_detail(response)}")
                )
            else:
                results.append(CheckResult("Groq key", True, "valid"))
                ids = sorted(m["id"] for m in response.json()["data"] if m.get("active", True))
                text = settings.groq_text_model
                results.append(
                    CheckResult(
                        "Groq text model", text in ids, f"{text} {'is listed' if text in ids else 'is not listed'}"
                    )
                )
                try:
                    results.append(_check_text_call(settings, http, headers))
                except httpx.HTTPError as exc:
                    results.append(CheckResult(TEXT_CALL_NAME, False, f"{text}: {exc}"))
                try:
                    results.append(_check_vision(settings, http, headers, ids))
                except httpx.HTTPError as exc:
                    results.append(CheckResult(VISION_NAME, False, f"{settings.groq_vision_model}: {exc}"))
    results.extend(_check_jina(settings, http))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.doctor", description="Check API keys and models.")
    parser.add_argument("--list-models", action="store_true", help="print every active Groq model id")
    args = parser.parse_args(argv)
    settings = get_settings()
    with httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0)) as http:
        if args.list_models:
            try:
                print("\n".join(list_models(settings, http)))
            except (AIServiceError, httpx.HTTPError) as exc:
                print(f"✗ could not list models: {exc}")
                return 1
            return 0
        results = check_models(settings, http)
    for r in results:
        print(f"{'✓' if r.ok else '✗'} {r.name}: {r.detail}")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
