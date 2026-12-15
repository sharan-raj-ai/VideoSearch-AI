"""Request/response handling for the real provider client, using a mock HTTP transport."""

import json

import httpx
import pytest

from src.ai_service import AIService, AIServiceError


def make_service(settings, handler):
    return AIService(settings=settings, client=httpx.Client(transport=httpx.MockTransport(handler)))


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
