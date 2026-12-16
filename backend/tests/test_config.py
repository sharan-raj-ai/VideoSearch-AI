from src.config import Settings


def test_empty_env_values_do_not_override_defaults(monkeypatch):
    monkeypatch.setenv("GROQ_VISION_MODEL", "")
    monkeypatch.setenv("GROQ_TEXT_MODEL", "")
    monkeypatch.setenv("GROQ_REASONING_FORMAT", "")
    s = Settings(_env_file=None)
    assert s.groq_vision_model == "qwen/qwen3.8-27b"
    assert s.groq_text_model == "openai/gpt-oss-20b"
    assert s.groq_reasoning_format == "hidden"


def test_reasoning_format_value_rule():
    assert Settings(_env_file=None).reasoning_format_value == "hidden"
    assert Settings(_env_file=None, groq_reasoning_format=" None ").reasoning_format_value is None
    assert Settings(_env_file=None, groq_reasoning_format=" parsed ").reasoning_format_value == "parsed"


def test_empty_reasoning_format_env_means_default(monkeypatch):
    monkeypatch.setenv("GROQ_REASONING_FORMAT", "")
    assert Settings(_env_file=None).groq_reasoning_format == "hidden"


def test_reasoning_format_value_is_lowercased():
    assert Settings(_env_file=None, groq_reasoning_format=" Hidden ").reasoning_format_value == "hidden"
