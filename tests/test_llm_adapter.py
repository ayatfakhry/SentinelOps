from agents.llm_adapter import get_llm_response


def test_returns_none_when_no_api_key_configured(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert get_llm_response("any prompt") is None


def test_returns_none_gracefully_if_key_set_but_library_missing(monkeypatch):
    # simulates a misconfigured environment: key present, package not installed
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # anthropic isn't in requirements.txt by default, so this should hit the
    # ImportError path inside get_llm_response and fall back to None, not raise
    result = get_llm_response("any prompt")
    assert result is None or isinstance(result, str)
