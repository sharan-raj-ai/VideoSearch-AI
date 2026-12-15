import httpx

from src import doctor
from src.config import Settings

_REAL_CLIENT = httpx.Client


def _settings(**kw) -> Settings:
    base = {"groq_api_key": "g", "jina_api_key": "j", "groq_vision_model": "vision-x", "groq_text_model": "txt-model"}
    return Settings(_env_file=None, **{**base, **kw})


MODELS = {
    "data": [{"id": "txt-model", "active": True}, {"id": "vision-x", "active": True}, {"id": "old", "active": False}]
}


def _client(vision=None) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/models"):
            return httpx.Response(200, json=MODELS)
        if url.endswith("/chat/completions"):
            if vision is not None:
                return vision(request)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": '{"colors": ["red", "green", "blue"]}'}}]}
            )
        if url.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"embedding": [0.1], "index": 0}]})
        if url.endswith("/rerank"):
            return httpx.Response(200, json={"results": []})
        return httpx.Response(404)

    return _REAL_CLIENT(transport=httpx.MockTransport(handler))


def test_all_ok():
    results = doctor.check_models(_settings(), _client())
    assert len(results) == 5
    assert all(r.ok for r in results), results


def test_vision_request_has_three_images_and_json_mode():
    seen = {}

    def vision(request):
        import json

        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"colors": []}'}}]})

    doctor.check_models(_settings(), _client(vision))
    content = seen["messages"][0]["content"]
    assert sum(1 for p in content if p["type"] == "image_url") == 3
    assert seen["response_format"] == {"type": "json_object"}
    assert seen["reasoning_format"] == "hidden"


def test_vision_404_names_model():
    results = doctor.check_models(
        _settings(), _client(lambda r: httpx.Response(404, json={"error": {"message": "model not found"}}))
    )
    vision = next(r for r in results if "vision" in r.name.lower())
    assert not vision.ok
    assert "vision-x" in vision.detail


def test_vision_400_reports_detail():
    msg = "too many images, max 1"
    results = doctor.check_models(_settings(), _client(lambda r: httpx.Response(400, json={"error": {"message": msg}})))
    vision = next(r for r in results if "vision" in r.name.lower())
    assert not vision.ok and msg in vision.detail


def test_vision_unparseable_json_fails():
    bad = lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})  # noqa: E731
    results = doctor.check_models(_settings(), _client(bad))
    assert not next(r for r in results if "vision" in r.name.lower()).ok


def test_vision_model_unset_lists_candidates():
    results = doctor.check_models(_settings(groq_vision_model=""), _client())
    vision = next(r for r in results if "vision" in r.name.lower())
    assert not vision.ok
    assert "GROQ_VISION_MODEL is not set" in vision.detail
    assert "vision-x" in vision.detail and "old" not in vision.detail


def test_missing_groq_key():
    results = doctor.check_models(_settings(groq_api_key=""), _client())
    assert any(not r.ok and "GROQ_API_KEY is not set" in r.detail for r in results)


def test_missing_jina_key():
    results = doctor.check_models(_settings(jina_api_key=""), _client())
    assert any(not r.ok and "JINA_API_KEY is not set" in r.detail for r in results)


def test_list_models_only_active():
    assert doctor.list_models(_settings(), _client()) == ["txt-model", "vision-x"]


def test_main_exit_codes(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "get_settings", lambda: _settings())
    monkeypatch.setattr(doctor.httpx, "Client", lambda **kw: _client())
    assert doctor.main([]) == 0
    assert "✓" in capsys.readouterr().out
    monkeypatch.setattr(doctor, "get_settings", lambda: _settings(groq_vision_model=""))
    assert doctor.main([]) == 1
    out = capsys.readouterr().out
    assert "✗" in out and "Candidates to try" in out
    monkeypatch.setattr(doctor, "get_settings", lambda: _settings())
    assert doctor.main(["--list-models"]) == 0
    assert capsys.readouterr().out.split() == ["txt-model", "vision-x"]
