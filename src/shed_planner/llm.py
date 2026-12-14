"""The only module that talks to the LLM provider.

The rest of the code speaks the Chat Completions message format (messages with
roles system / user / assistant / tool, and tools as JSON Schema). This module
sends it to one of two providers, chosen in `.env`:

- LLM_PROVIDER=gemini (default): the native Gemini API (generateContent), with
  the key in the x-goog-api-key header. New Google AI Studio keys (starting
  with "AQ.") are rejected by Gemini's OpenAI-compatible endpoint, but work here.
  This module converts the messages to Gemini's format and the answer back.
- LLM_PROVIDER=openai: any Chat Completions API (OpenAI, or others via
  LLM_BASE_URL), through the `openai` library.

Either way chat() returns an object with .content, .tool_calls and .model_dump().
"""

import json
import os
import sys
import time
from dataclasses import dataclass, field

import httpx
from dotenv import load_dotenv

load_dotenv()

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = {"gemini": "gemini-flash-latest", "openai": "gpt-4o-mini"}
DEFAULT_FALLBACK_MODEL = "gemini-flash-lite-latest"  # lighter model, used when the main one is overloaded
RETRY_STATUS = {429, 500, 503}  # busy or temporary errors: worth trying again
RETRY_WAITS = [3, 10, 20]  # seconds to wait before each retry of a model
TIMEOUT_SECONDS = 120  # long answers with tools can take a while on a busy day
CONNECT_TIMEOUT_SECONDS = 10  # but reaching the server must be quick, or the network is down
TEMPERATURE = 0.2  # low: consistent answers, few inventions; not 0, so questions sound natural


class LLMError(RuntimeError):
    """The provider refused or failed the request. The message holds its reason."""


def provider() -> str:
    return os.getenv("LLM_PROVIDER", "gemini").strip().lower()


def is_configured() -> bool:
    """True if an API key is available."""
    return bool(os.getenv("LLM_API_KEY", "").strip())


def model_name() -> str:
    return os.getenv("LLM_MODEL", DEFAULT_MODEL.get(provider(), "")).strip()


def chat(messages: list[dict], tools: list[dict] | None = None):
    """Send the conversation to the LLM and return the assistant message
    (an object with `.content` and `.tool_calls`)."""
    if provider() == "openai":
        return _chat_openai(messages, tools)
    return _chat_gemini(messages, tools)


# ------------------------------------------------------------ OpenAI-compatible


def _chat_openai(messages: list[dict], tools: list[dict] | None):
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url=os.getenv("LLM_BASE_URL") or None)
    kwargs: dict = {"model": model_name(), "messages": messages, "temperature": TEMPERATURE}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    return client.chat.completions.create(**kwargs).choices[0].message


# ------------------------------------------------------------ native Gemini


@dataclass
class _Function:
    name: str
    arguments: str  # JSON text, as in Chat Completions


@dataclass
class _ToolCall:
    id: str
    function: _Function
    type: str = "function"


@dataclass
class GeminiMessage:
    """The model's answer, shaped like a Chat Completions assistant message.
    `parts` keeps Gemini's original parts (including thought signatures, which
    Gemini requires back in the next request)."""

    content: str | None
    tool_calls: list[_ToolCall] | None
    parts: list[dict] = field(default_factory=list)

    def model_dump(self, **_) -> dict:
        message: dict = {"role": "assistant", "_gemini_parts": self.parts}
        if self.content:
            message["content"] = self.content
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in self.tool_calls
            ]
        return message


def to_gemini_request(messages: list[dict], tools: list[dict] | None) -> dict:
    """Convert Chat Completions messages and tools to a generateContent body."""
    system = [m["content"] for m in messages if m["role"] == "system"]
    contents: list[dict] = []
    call_names: dict[str, str] = {}  # tool_call_id -> function name
    for m in messages:
        role = m["role"]
        if role == "user":
            contents.append({"role": "user", "parts": [{"text": m["content"]}]})
        elif role == "assistant":
            for call in m.get("tool_calls") or []:
                call_names[call["id"]] = call["function"]["name"]
            parts = m.get("_gemini_parts")
            if not parts:  # message that did not come from Gemini
                parts = [{"text": m["content"]}] if m.get("content") else []
                parts += [{"functionCall": {"name": c["function"]["name"],
                                            "args": json.loads(c["function"]["arguments"] or "{}")}}
                          for c in m.get("tool_calls") or []]
            contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            part = {"functionResponse": {"name": call_names.get(m["tool_call_id"], "tool"),
                                         "response": json.loads(m["content"])}}
            # results of several calls from one turn go back together
            if contents and contents[-1]["role"] == "user" and "functionResponse" in contents[-1]["parts"][0]:
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})
    body: dict = {"contents": contents, "generationConfig": {"temperature": TEMPERATURE}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
    if tools:
        body["tools"] = [{"functionDeclarations": [
            {"name": t["function"]["name"], "description": t["function"]["description"],
             "parameters": t["function"]["parameters"]}
            for t in tools
        ]}]
    return body


def from_gemini_response(data: dict) -> GeminiMessage:
    """Convert a generateContent response to a GeminiMessage."""
    candidates = data.get("candidates") or []
    if not candidates:
        reason = data.get("promptFeedback", {}).get("blockReason", "no answer")
        raise LLMError(f"Gemini returned no answer ({reason})")
    parts = candidates[0].get("content", {}).get("parts", [])
    texts = [p["text"] for p in parts if "text" in p and not p.get("thought")]
    calls = [
        _ToolCall(id=f"call_{i}", function=_Function(p["functionCall"]["name"],
                                                     json.dumps(p["functionCall"].get("args", {}))))
        for i, p in enumerate(parts) if "functionCall" in p
    ]
    return GeminiMessage(content="".join(texts) or None, tool_calls=calls or None, parts=parts)


def _post_gemini(url: str, body: dict, transport=None) -> httpx.Response:
    headers = {"x-goog-api-key": os.getenv("LLM_API_KEY", "").strip()}
    timeout = httpx.Timeout(TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
    with httpx.Client(timeout=timeout, transport=transport) as client:
        return client.post(url, headers=headers, json=body)


def _error_text(response: httpx.Response) -> str:
    try:
        return response.json().get("error", {}).get("message", response.text)
    except ValueError:
        return response.text


def _daily_quota_used_up(error_text: str) -> bool:
    """Free keys get a fixed number of requests per model per day (for example 20).
    Gemini says "per day" or "PerDay" in the 429 message when that is the reason."""
    text = error_text.lower()
    return "per day" in text or "perday" in text


def _chat_gemini(messages: list[dict], tools: list[dict] | None, transport=None,
                 sleep=time.sleep) -> GeminiMessage:
    """Call Gemini. If the model is busy (429/500/503) or does not answer in
    time, wait and try again;
    after that, try the fallback model. Other errors (bad key, bad request)
    are raised at once, because trying again will not help."""
    body = to_gemini_request(messages, tools)
    fallback = os.getenv("LLM_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL).strip()
    models = [model_name()] + ([fallback] if fallback and fallback != model_name() else [])
    last_error = ""
    for model in models:
        url = os.getenv("LLM_BASE_URL") or GEMINI_URL.format(model=model)
        for wait in [0] + RETRY_WAITS:
            if wait:
                # say so on the console, so a long wait does not look like a hang
                print(f"[llm] {last_error} - trying again in {wait} s", file=sys.stderr, flush=True)
                sleep(wait)
            try:
                response = _post_gemini(url, body, transport)
            except httpx.ConnectError as error:  # no route to Google at all: retrying will not help
                raise LLMError(f"Cannot connect to Gemini - check the internet connection ({error})") from error
            except httpx.TransportError as error:  # timeout or lost connection: worth retrying
                last_error = f"Gemini ({model}): {type(error).__name__}"
                continue
            if response.status_code == 200:
                return from_gemini_response(response.json())
            last_error = f"Gemini {response.status_code} ({model}): {_error_text(response)}"
            if response.status_code not in RETRY_STATUS:
                raise LLMError(last_error)
            if _daily_quota_used_up(last_error):
                # waiting seconds will not help: go straight to the next model
                print(f"[llm] daily quota of {model} is used up - moving to the next model",
                      file=sys.stderr, flush=True)
                break
    raise LLMError(last_error + " (tried again and with the fallback model)")


# ------------------------------------------------------------ connection check


def check() -> None:
    """Command `uv run shed-planner-check`: one short call, prints the result."""
    print(f"provider={provider()} model={model_name()} key set={is_configured()}")
    if not is_configured():
        print("FAIL: LLM_API_KEY is missing in .env")
        return
    try:
        answer = chat([{"role": "user", "content": "Reply with the single word: OK"}])
        print("OK, the model answered:", answer.content)
    except Exception as error:  # print everything the provider said
        print("FAIL:", error)
