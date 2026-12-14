"""Tests for the Gemini adapter in llm.py, with a fake HTTP server (no key needed)."""

import json

import httpx

import pytest

from shed_planner import llm
from shed_planner.assistant import TOOLS, Assistant


@pytest.fixture(autouse=True)
def fresh_models(monkeypatch):
    """Each test starts with every model available and no LLM_BASE_URL."""
    llm._unavailable.clear()
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    yield
    llm._unavailable.clear()


def fake_gemini(replies, seen):
    """An httpx transport that answers like Gemini, recording each request."""
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"headers": dict(request.headers), "body": json.loads(request.content)})
        return httpx.Response(200, json=replies.pop(0))
    return httpx.MockTransport(handler)


def text_reply(text):
    return {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]}


def call_reply(name, args):
    return {"candidates": [{"content": {"role": "model", "parts": [
        {"functionCall": {"name": name, "args": args}, "thoughtSignature": "sig-123"}]}}]}


def test_key_goes_in_x_goog_api_key_header_only(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "AQ.test-key")
    seen = []
    message = llm._chat_gemini([{"role": "user", "content": "hi"}], None,
                               transport=fake_gemini([text_reply("שלום")], seen))
    assert message.content == "שלום" and message.tool_calls is None
    headers = seen[0]["headers"]
    assert headers["x-goog-api-key"] == "AQ.test-key"
    assert "authorization" not in headers          # one credential only


def test_request_conversion():
    body = llm.to_gemini_request(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}], TOOLS)
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"
    assert body["contents"] == [{"role": "user", "parts": [{"text": "q"}]}]
    names = [f["name"] for f in body["tools"][0]["functionDeclarations"]]
    assert names == ["calculate_shopping_list", "search_guide"]
    assert body["generationConfig"]["temperature"] == llm.TEMPERATURE


def test_full_tool_round_trip_keeps_thought_signature(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "AQ.test-key")
    spec = {"width_m": 3, "depth_m": 2, "height_m": 2.1, "door": "single",
            "windows": [], "floor": "osb_on_joists"}
    seen = []
    transport = fake_gemini([call_reply("calculate_shopping_list", spec), text_reply("סיכום")], seen)
    assistant = Assistant(chat_fn=lambda m, t: llm._chat_gemini(m, t, transport=transport))
    assert assistant.send("מחסן 3 על 2") == "סיכום"
    assert assistant.last_list is not None
    second = seen[1]["body"]["contents"]
    assert second[1]["parts"][0]["thoughtSignature"] == "sig-123"      # sent back unchanged
    response = second[2]["parts"][0]["functionResponse"]
    assert response["name"] == "calculate_shopping_list" and response["response"]["ok"] is True


def test_error_message_is_shown(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "bad")
    transport = httpx.MockTransport(lambda r: httpx.Response(
        400, json={"error": {"message": "API key not valid"}}))
    try:
        llm._chat_gemini([{"role": "user", "content": "hi"}], None, transport=transport)
    except llm.LLMError as error:
        assert "400" in str(error) and "API key not valid" in str(error)
    else:
        raise AssertionError("expected LLMError")


def test_busy_model_switches_to_fallback_at_once(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "AQ.test-key")
    monkeypatch.setenv("LLM_MODEL", "main-model")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "small-model")
    urls = []

    def handler(request):
        urls.append(str(request.url))
        if "main-model" in str(request.url):
            return httpx.Response(503, json={"error": {"message": "high demand"}})
        return httpx.Response(200, json=text_reply("תשובה"))

    waits = []
    message = llm._chat_gemini([{"role": "user", "content": "hi"}], None,
                               transport=httpx.MockTransport(handler), sleep=waits.append)
    assert message.content == "תשובה"
    assert len(urls) == 2 and "small-model" in urls[-1]
    assert waits == []  # no waiting while another model can answer


def test_waits_only_when_all_models_are_busy(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "AQ.test-key")
    monkeypatch.setattr(llm, "DEFAULT_FALLBACK_MODELS", ["small-model"])
    monkeypatch.setenv("LLM_MODEL", "main-model")
    monkeypatch.delenv("LLM_FALLBACK_MODEL", raising=False)
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) <= 2:  # first round: both busy
            return httpx.Response(503, json={"error": {"message": "high demand"}})
        return httpx.Response(200, json=text_reply("תשובה"))

    waits = []
    message = llm._chat_gemini([{"role": "user", "content": "hi"}], None,
                               transport=httpx.MockTransport(handler), sleep=waits.append)
    assert message.content == "תשובה" and waits == [llm.RETRY_WAITS[0]]


def test_missing_model_is_skipped(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "AQ.test-key")
    monkeypatch.setenv("LLM_MODEL", "old-model")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "small-model")

    def handler(request):
        if "old-model" in str(request.url):
            return httpx.Response(404, json={"error": {"message": "not found"}})
        return httpx.Response(200, json=text_reply("תשובה"))

    message = llm._chat_gemini([{"role": "user", "content": "hi"}], None,
                               transport=httpx.MockTransport(handler), sleep=lambda s: None)
    assert message.content == "תשובה" and "old-model" in llm._unavailable


def test_bad_key_is_not_retried(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "bad")
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, json={"error": {"message": "API key not valid"}})

    try:
        llm._chat_gemini([{"role": "user", "content": "hi"}], None,
                         transport=httpx.MockTransport(handler), sleep=lambda s: None)
    except llm.LLMError:
        pass
    assert len(calls) == 1


def test_timeout_is_retried(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "AQ.test-key")
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json=text_reply("תשובה"))

    message = llm._chat_gemini([{"role": "user", "content": "hi"}], None,
                               transport=httpx.MockTransport(handler), sleep=lambda s: None)
    assert message.content == "תשובה" and len(calls) == 2


def test_no_connection_fails_fast_with_a_clear_message(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "AQ.test-key")
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ConnectError("no route", request=request)

    try:
        llm._chat_gemini([{"role": "user", "content": "hi"}], None,
                         transport=httpx.MockTransport(handler), sleep=lambda s: None)
    except llm.LLMError as error:
        assert "internet" in str(error)
    else:
        raise AssertionError("expected LLMError")
    assert len(calls) == 1


def test_daily_quota_moves_to_fallback_without_waiting(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "AQ.test-key")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    urls, waits = [], []

    def handler(request):
        urls.append(str(request.url))
        if "lite" not in str(request.url):
            return httpx.Response(429, json={"error": {"message":
                "Generate content requests per day limit exceeded on Free Tier."}})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "OK"}]}}]})

    answer = llm._chat_gemini([{"role": "user", "content": "hi"}], None,
                              transport=httpx.MockTransport(handler), sleep=waits.append)
    assert answer.content == "OK"
    assert len(urls) == 2 and waits == []
    # the next call does not ask the used-up model again
    urls.clear()
    llm._chat_gemini([{"role": "user", "content": "hi"}], None,
                     transport=httpx.MockTransport(handler), sleep=waits.append)
    assert len(urls) == 1 and "lite" in urls[0]
