"""Request/response handling for the real provider client, using a mock HTTP transport."""

import json

import httpx
import pytest

from src.ai_service import (
    GROQ_QUOTA_MESSAGE,
    JINA_QUOTA_MESSAGE,
    AIService,
    AIServiceError,
    QuotaExceededError,
    RateLimitBusy,
)


def make_service(settings, handler, **kwargs):
    return AIService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(handler)), **kwargs)


def test_embed_texts_batches_and_sets_task(settings):
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        assert request.headers["authorization"] == "Bearer test"
        data = [{"index": i, "embedding": [float(i)] * 3} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": data})

    service = make_service(settings, handler)  # batch size 4 in the test settings
    vectors = service.embed_texts([f"t{i}" for i in range(6)])
    assert len(vectors) == 6
    assert [len(c["input"]) for c in calls] == [4, 2]
    assert calls[0]["task"] == "retrieval.passage"
    assert calls[0]["model"] == settings.embedding_model
    assert calls[0]["input"][0] == {"text": "t0"}

    service.embed_texts(["query"], is_query=True)
    assert calls[-1]["task"] == "retrieval.query"


def test_embed_images_sends_base64(settings, tmp_path):
    image = tmp_path / "f.jpg"
    image.write_bytes(b"\xff\xd8fakejpeg")
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1]}]})

    make_service(settings, handler).embed_images([str(image)])
    assert seen["input"] == [{"image": "/9hmYWtlanBlZw=="}]


def test_rerank_maps_scores_back_to_input_order(settings):
    def handler(request):
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.2},
                ]
            },
        )

    assert make_service(settings, handler).rerank("q", ["a", "b"]) == [0.2, 0.9]


def test_transcribe_parses_verbose_json_segments(settings, tmp_path):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"ID3")

    def handler(request):
        assert b"verbose_json" in request.content
        return httpx.Response(
            200,
            json={
                "segments": [
                    {"start": 0.0, "end": 2.5, "text": " Hello there "},
                    {"start": 2.5, "end": 3.0, "text": "   "},
                ]
            },
        )

    segments = make_service(settings, handler).transcribe(str(audio))
    assert segments == [{"start": 0.0, "end": 2.5, "text": "Hello there"}]


def test_client_errors_are_not_retried_and_raise_cleanly(settings):
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(401, json={"detail": "bad key"})

    with pytest.raises(AIServiceError):
        make_service(settings, handler).embed_texts(["x"])
    assert len(attempts) == 1


def test_missing_key_gives_actionable_error(settings):
    settings.jina_api_key = ""
    with pytest.raises(AIServiceError, match="JINA_API_KEY"):
        make_service(settings, lambda r: httpx.Response(200)).embed_texts(["x"])


GROQ_DAILY = {"error": {"message": "Rate limit reached for model x ... requests per day (RPD): Limit 1000 ..."}}
GROQ_MINUTE = {"error": {"message": "Rate limit reached ... requests per minute (RPM): Limit 30 ..."}}


def _chat_call(service):
    return service._chat({"model": "m", "messages": []}, "groq_text")


def test_groq_daily_limit_raises_quota_error_without_retry(settings):
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(429, json=GROQ_DAILY)

    with pytest.raises(QuotaExceededError) as info:
        _chat_call(make_service(settings, handler))
    assert str(info.value) == "Groq daily limit reached, try again tomorrow or use another key"
    assert str(info.value) == GROQ_QUOTA_MESSAGE
    assert isinstance(info.value, AIServiceError)
    assert len(attempts) == 1


def test_groq_per_minute_429_still_retries(settings, monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda s: None)
    attempts = []

    def handler(request):
        attempts.append(1)
        if len(attempts) < 3:
            return httpx.Response(429, json=GROQ_MINUTE)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    body = _chat_call(make_service(settings, handler))
    assert body["choices"][0]["message"]["content"] == "ok"
    assert len(attempts) == 3


def test_transcribe_daily_limit_raises_quota_error(settings, tmp_path):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"ID3")
    service = make_service(settings, lambda r: httpx.Response(429, json=GROQ_DAILY))
    with pytest.raises(QuotaExceededError):
        service.transcribe(str(audio))


@pytest.mark.parametrize(
    "status, body",
    [(402, {"detail": "Payment required"}), (403, {"detail": "Insufficient Balance on this key"})],
)
def test_jina_quota_errors(settings, status, body):
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(status, json=body)

    with pytest.raises(QuotaExceededError) as info:
        make_service(settings, handler).embed_texts(["x"])
    assert str(info.value) == "Jina free token balance used up, create a new free key at https://jina.ai"
    assert str(info.value) == JINA_QUOTA_MESSAGE
    assert len(attempts) == 1


def test_jina_plain_403_is_not_quota(settings):
    service = make_service(settings, lambda r: httpx.Response(403, json={"detail": "forbidden"}))
    with pytest.raises(AIServiceError) as info:
        service.embed_texts(["x"])
    assert not isinstance(info.value, QuotaExceededError)


def test_usage_counts_jina_tokens(settings):
    def handler(request):
        if request.url.path.endswith("/rerank"):
            return httpx.Response(
                200, json={"results": [{"index": 0, "relevance_score": 0.5}], "usage": {"total_tokens": 7}}
            )
        body = json.loads(request.content)
        data = [{"index": i, "embedding": [0.0]} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": data, "usage": {"total_tokens": 10}})

    service = make_service(settings, handler)
    assert service.usage() == {
        "groq_vision": 0,
        "groq_text": 0,
        "groq_whisper": 0,
        "jina_embed_inputs": 0,
        "jina_rerank": 0,
        "jina_tokens": 0,
    }
    service.embed_texts([f"t{i}" for i in range(6)])  # batches of 4 and 2
    service.rerank("q", ["a"])
    usage = service.usage()
    assert usage["jina_embed_inputs"] == 6
    assert usage["jina_rerank"] == 1
    assert usage["jina_tokens"] == 10 + 10 + 7
    usage["jina_tokens"] = 0  # a copy: mutating it must not affect the service
    assert service.usage()["jina_tokens"] == 27


def test_groq_calls_go_through_rate_limiter(settings, tmp_path):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"ID3")

    def handler(request):
        if "transcriptions" in request.url.path:
            return httpx.Response(200, json={"segments": []})
        return httpx.Response(200, json={"choices": []})

    service = make_service(settings, handler, groq_rpm=5)
    acquired = []
    service._groq_limiter.acquire = lambda max_wait=None: acquired.append(1)
    service.transcribe(str(audio))
    _chat_call(service)
    assert len(acquired) == 2
    assert service.usage()["groq_whisper"] == 1
    assert service.usage()["groq_text"] == 1


def test_fast_retry_gives_up_quickly(settings, monkeypatch):
    slept = []
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda s: slept.append(s))
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(503)

    with pytest.raises(AIServiceError):
        make_service(settings, handler, fast_retry=True).embed_texts(["x"])
    assert len(attempts) == 2
    assert sum(slept) <= 5


def test_fast_mode_limiter_busy_raises_quickly(settings):
    calls = []
    service = make_service(
        settings, lambda r: calls.append(1) or httpx.Response(200, json={}), groq_rpm=1, fast_retry=True
    )
    slept = []
    service._groq_limiter._sleep = slept.append
    service._chat({"model": "m"}, "groq_text")  # takes the only slot
    with pytest.raises(RateLimitBusy):
        service._chat({"model": "m"}, "groq_text")
    assert slept == []
    assert len(calls) == 1  # no HTTP call for the refused request


def test_normal_mode_limiter_waits_instead_of_raising(settings):
    service = make_service(settings, lambda r: httpx.Response(200, json={}), groq_rpm=1)
    slept = []
    service._groq_limiter._sleep = lambda s: (slept.append(s), service._groq_limiter._stamps.clear())
    service._chat({"model": "m"}, "groq_text")
    service._chat({"model": "m"}, "groq_text")
    assert len(slept) == 1


def test_fast_retry_stops_after_delay(settings, monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr("tenacity.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda s: None)
    attempts = []

    def handler(request):
        attempts.append(1)
        clock["now"] += 6.0  # the first attempt alone used more than the 5 s budget
        return httpx.Response(503)

    with pytest.raises(AIServiceError):
        make_service(settings, handler, fast_retry=True).embed_texts(["x"])
    assert len(attempts) == 1


def test_fast_mode_uses_short_http_timeout(settings):
    service = AIService(settings=settings, fast_retry=True)
    assert service.http.timeout.read == 10.0
    assert service.http.timeout.connect == 5.0
    assert AIService(settings=settings).http.timeout.read == 120.0


# ---------- Groq vision/text methods ----------


def _chat_reply(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def _sheet_file(tmp_path, name, size=(1280, 360)):
    from PIL import Image

    p = tmp_path / name
    Image.new("RGB", size, (30, 30, 30)).save(p)
    return str(p)


def _frame_files(tmp_path, n):
    from PIL import Image

    paths = []
    for i in range(n):
        p = tmp_path / f"w{i}.jpg"
        Image.new("RGB", (64, 36), (i * 40, 0, 0)).save(p)
        paths.append((12.0 + i, str(p)))
    return paths


def _rows_reply(*texts):
    events = [{"row": i + 1, "description": t} for i, t in enumerate(texts)]
    return _chat_reply(json.dumps({"events": events}))


def test_describe_window_sends_one_grid_image(settings, tmp_path):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return _rows_reply("  A person opens the door.  ")

    service = make_service(settings, handler)
    text = service.describe_window(_frame_files(tmp_path, 3))
    assert text == "A person opens the door."
    assert seen["model"] == settings.groq_vision_model
    assert seen["response_format"] == {"type": "json_object"}
    parts = seen["messages"][0]["content"]
    images = [p for p in parts if p["type"] == "image_url"]
    assert len(images) == 1
    assert images[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert service.usage()["groq_vision"] == 1


def test_describe_windows_one_call_one_image_maps_rows(settings, tmp_path):
    import base64
    import io

    from PIL import Image

    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return _rows_reply("one", "two", "three", "four")

    windows = [_frame_files(tmp_path, 3) for _ in range(4)]
    result = make_service(settings, handler).describe_windows(windows)
    assert result == ["one", "two", "three", "four"]
    assert len(calls) == 1
    images = [p for p in calls[0]["messages"][0]["content"] if p["type"] == "image_url"]
    assert len(images) == 1
    data = base64.b64decode(images[0]["image_url"]["url"].split(",", 1)[1])
    assert Image.open(io.BytesIO(data)).width == 960


def test_describe_windows_missing_or_empty_row_is_none(settings, tmp_path):
    reply = _chat_reply(json.dumps({"events": [{"row": 1, "description": "a"}, {"row": 3, "description": "  "}]}))
    windows = [_frame_files(tmp_path, 2) for _ in range(3)]
    assert make_service(settings, lambda r: reply).describe_windows(windows) == ["a", None, None]


def test_describe_windows_failure_gives_all_none_and_quota_propagates(settings, tmp_path, monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda s: None)
    windows = [_frame_files(tmp_path, 1) for _ in range(2)]
    assert make_service(settings, lambda r: httpx.Response(500)).describe_windows(windows) == [None, None]
    with pytest.raises(QuotaExceededError):
        make_service(settings, lambda r: httpx.Response(429, json=GROQ_DAILY)).describe_windows(windows)


def test_describe_windows_retries_with_scaled_budget(settings, tmp_path):
    seen = []
    service = make_service(settings, _scripted([_chat_reply(""), _rows_reply("x")], seen))
    assert service.describe_windows([_frame_files(tmp_path, 1)] * 4) == ["x", None, None, None]
    assert [p["max_tokens"] for p in seen] == [1600, 4000]


def test_describe_window_empty_raises(settings, tmp_path):
    service = make_service(settings, lambda r: _chat_reply("   "))
    with pytest.raises(AIServiceError):
        service.describe_window(_frame_files(tmp_path, 1))


def test_rewrite_query_parses_and_filters(settings):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return _chat_reply(
            json.dumps({"queries": [" door opens ", "door opens", "the door", "a", "person at door", "x"]})
        )

    service = make_service(settings, handler)
    result = service.rewrite_query("door opens")
    assert result == ["the door", "a", "person at door"]
    assert seen["model"] == settings.groq_text_model
    assert seen["response_format"] == {"type": "json_object"}
    assert service.usage()["groq_text"] == 1


def test_rewrite_query_dedups_and_keeps_order(settings):
    service = make_service(settings, lambda r: _chat_reply(json.dumps({"queries": ["b", "b", "a"]})))
    assert service.rewrite_query("q") == ["b", "a"]


def test_rewrite_query_empty_on_server_error(settings, monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda s: None)
    service = make_service(settings, lambda r: httpx.Response(500, text="boom"))
    assert service.rewrite_query("door") == []


def test_rewrite_query_empty_on_malformed(settings):
    assert make_service(settings, lambda r: _chat_reply("not json")).rewrite_query("q") == []
    assert make_service(settings, lambda r: _chat_reply('{"queries": "x"}')).rewrite_query("q") == []
    assert make_service(settings, lambda r: _chat_reply('{"queries": [1, null]}')).rewrite_query("q") == []


def test_rewrite_query_propagates_quota(settings):
    def handler(request):
        return httpx.Response(429, json={"error": {"message": "Rate limit reached ... per day (TPD)"}})

    with pytest.raises(QuotaExceededError):
        make_service(settings, handler).rewrite_query("q")


def test_verify_sends_one_stacked_image_and_json_mode(settings, tmp_path):
    from src.ai_service import VERIFY_PROMPT

    sheets = [_sheet_file(tmp_path, f"s{i}.jpg") for i in range(2)]
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return _chat_reply('{"verdicts": []}')

    raw = make_service(settings, handler).verify("when was the door opened", sheets)
    assert raw == '{"verdicts": []}'
    assert seen["response_format"] == {"type": "json_object"}
    parts = seen["messages"][0]["content"]
    assert len([p for p in parts if p["type"] == "image_url"]) == 1
    assert "when was the door opened" in parts[0]["text"]
    assert VERIFY_PROMPT.split("{question}")[0] in parts[0]["text"]


def test_verify_propagates_errors(settings, tmp_path, monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda s: None)
    p = _sheet_file(tmp_path, "s.jpg")
    service = make_service(settings, lambda r: httpx.Response(500, text="boom"))
    with pytest.raises(AIServiceError):
        service.verify("q", [p])


def test_verify_prompt_contract():
    from src.ai_service import VERIFY_PROMPT

    for needle in (
        "1..n",
        "JSON",
        "verdicts",
        "candidate",
        "match",
        "timestamp",
        "explanation",
        "unsure",
        "seconds",
        "null",
    ):
        assert needle in VERIFY_PROMPT


def _collect_payloads(settings, tmp_path):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        content = seen[-1]["messages"][0]["content"]
        if isinstance(content, str) and "queries" in content:
            return _chat_reply('{"queries": ["a"]}')
        return _rows_reply("A person opens the door.")

    service = make_service(settings, handler)
    service.describe_window(_frame_files(tmp_path, 1))
    service.rewrite_query("door")
    service.verify("door", [_sheet_file(tmp_path, "s.jpg")])
    return seen


def test_reasoning_format_only_on_vision_calls(settings, tmp_path):
    describe, rewrite, verify = _collect_payloads(settings, tmp_path)
    assert "reasoning_format" not in rewrite
    assert describe["reasoning_format"] == "hidden"
    assert verify["reasoning_format"] == "hidden"


def test_chat_payload_token_caps(settings, tmp_path):
    seen = _collect_payloads(settings, tmp_path)
    assert [p["max_tokens"] for p in seen] == [400, 400, 800]


@pytest.mark.parametrize("value", ["none", " None ", "NONE"])
def test_none_reasoning_format_omits_the_field(settings, tmp_path, value):
    s = settings.model_copy(update={"groq_reasoning_format": value})
    assert all("reasoning_format" not in p for p in _collect_payloads(s, tmp_path))


def test_think_blocks_are_stripped_before_parsing(settings, tmp_path):
    sheet = _sheet_file(tmp_path, "s.jpg")
    raw = make_service(settings, lambda r: _chat_reply('<think>blah\nmore</think>{"verdicts": []}')).verify(
        "q", [sheet]
    )
    assert json.loads(raw) == {"verdicts": []}
    rewrites = make_service(settings, lambda r: _chat_reply('<think>x</think>{"queries": ["a person at the door"]}'))
    assert rewrites.rewrite_query("door") == ["a person at the door"]


def test_describe_stores_only_the_sentence_after_think(settings, tmp_path):
    service = make_service(
        settings,
        lambda r: _chat_reply('<think>x</think>{"events": [{"row": 1, "description": "A person opens the door."}]}'),
    )
    assert service.describe_window(_frame_files(tmp_path, 1)) == "A person opens the door."
    unterminated = make_service(settings, lambda r: _chat_reply("<think>endless reasoning"))
    with pytest.raises(AIServiceError):
        unterminated.describe_window(_frame_files(tmp_path, 1))


# ---------- reasoning_effort and empty-reply retry ----------


def test_default_vision_payloads_send_reasoning_effort_none(settings, tmp_path):
    describe, rewrite, verify = _collect_payloads(settings, tmp_path)
    assert describe["reasoning_effort"] == "none"
    assert verify["reasoning_effort"] == "none"
    assert "reasoning_effort" not in rewrite


@pytest.mark.parametrize("value", ["omit", " OMIT ", "Omit"])
def test_omit_reasoning_effort_removes_the_field(settings, tmp_path, value):
    s = settings.model_copy(update={"groq_vision_reasoning_effort": value})
    assert all("reasoning_effort" not in p for p in _collect_payloads(s, tmp_path))


def _scripted(replies, seen):
    def handler(request):
        seen.append(json.loads(request.content))
        return replies[min(len(seen), len(replies)) - 1]

    return handler


def test_empty_describe_reply_retries_with_bigger_budget(settings, tmp_path):
    seen = []
    service = make_service(settings, _scripted([_chat_reply(""), _rows_reply("A person waves.")], seen))
    assert service.describe_window(_frame_files(tmp_path, 1)) == "A person waves."
    assert [p["max_tokens"] for p in seen] == [400, 1200]


def test_two_empty_describe_replies_still_raise(settings, tmp_path):
    seen = []
    service = make_service(settings, _scripted([_chat_reply("")], seen))
    with pytest.raises(AIServiceError):
        service.describe_window(_frame_files(tmp_path, 1))
    assert len(seen) == 2


def test_finish_reason_length_triggers_describe_retry(settings, tmp_path):
    seen = []
    truncated = httpx.Response(200, json={"choices": [{"message": {"content": "A per"}, "finish_reason": "length"}]})
    service = make_service(settings, _scripted([truncated, _rows_reply("A person waves.")], seen))
    assert service.describe_window(_frame_files(tmp_path, 1)) == "A person waves."
    assert [p["max_tokens"] for p in seen] == [400, 1200]


def test_verify_retries_once_on_empty_reply(settings, tmp_path):
    seen = []
    sheet = _sheet_file(tmp_path, "s.jpg")
    service = make_service(settings, _scripted([_chat_reply(""), _chat_reply('{"verdicts": []}')], seen))
    assert service.verify("door", [sheet]) == '{"verdicts": []}'
    assert [p["max_tokens"] for p in seen] == [800, 1600]


def test_retry_after_header_sets_wait(settings):
    from types import SimpleNamespace

    from tenacity import wait_exponential

    from src.ai_service import _retry_after_wait

    wait = _retry_after_wait(wait_exponential(multiplier=2, min=2, max=60))

    def state(status, headers, attempt=1):
        response = httpx.Response(status, headers=headers, request=httpx.Request("POST", "http://x"))
        exc = httpx.HTTPStatusError("e", request=response.request, response=response)
        return SimpleNamespace(outcome=SimpleNamespace(exception=lambda: exc), attempt_number=attempt)

    assert wait(state(429, {"retry-after": "3"})) == 4
    assert wait(state(429, {"retry-after": "500"})) == 65
    assert wait(state(429, {"retry-after": "soon"}, attempt=2)) == 4  # exponential fallback
    assert wait(state(503, {"retry-after": "3"}, attempt=1)) == 2


def test_normal_retry_allows_eight_attempts_and_waits_retry_after(settings, monkeypatch):
    slept = []
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda s: slept.append(s))
    attempts = []

    def handler(request):
        attempts.append(1)
        return httpx.Response(429, json=GROQ_MINUTE, headers={"retry-after": "3"})

    with pytest.raises(httpx.HTTPStatusError):
        _chat_call(make_service(settings, handler))
    assert len(attempts) == 8
    assert slept == [4.0] * 7
