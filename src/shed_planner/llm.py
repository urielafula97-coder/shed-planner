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
# Models to switch to when the main one is busy or its quota is used up. On a free key
# each model has its OWN daily quota, so switching gives more requests per day.
# A name that does not exist (404) is simply skipped.
DEFAULT_FALLBACK_MODELS = ["gemini-flash-lite-latest", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
DEFAULT_FALLBACK_MODEL = DEFAULT_FALLBACK_MODELS[0]
RETRY_STATUS = {429, 500, 503}  # busy or temporary errors: worth trying another model
SKIP_STATUS = {404}  # this model name does not exist (any more): skip it
RETRY_WAITS = [3, 10, 20]  # seconds to wait before another round, only when ALL models were busy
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


# Models that cannot be used until the program restarts: daily quota used up, or
# the name does not exist. Later calls skip them at once instead of asking again.
_unavailable: dict[str, str] = {}


def model_chain() -> list[str]:
    """The main model, then the fallbacks from .env (comma separated), then the defaults."""
    extra = [m.strip() for m in os.getenv("LLM_FALLBACK_MODEL", "").split(",") if m.strip()]
    chain: list[str] = []
    for model in [model_name()] + extra + DEFAULT_FALLBACK_MODELS:
        if model and model not in chain:
            chain.append(model)
    return chain


def _log(text: str) -> None:
    print(f"[llm] {text}", file=sys.stderr, flush=True)  # on the console, so waiting does not look like a hang


def _chat_gemini(messages: list[dict], tools: list[dict] | None, transport=None,
                 sleep=time.sleep) -> GeminiMessage:
    """Call Gemini, switching models automatically.

    Busy (429/500/503) or no answer in time: move AT ONCE to the next model.
    Daily quota used up or model not found: remember it and skip it from now on.
    Only when every model was busy in a round, wait a little and do another round.
    Bad key, bad request or no internet: raise at once, another model will not help."""
    body = to_gemini_request(messages, tools)
    last_error = ""
    for round_number, wait in enumerate([0] + RETRY_WAITS):
        models = [m for m in model_chain() if m not in _unavailable]
        if not models:
            break
        if wait:
            _log(f"all models are busy - trying again in {wait} s")
            sleep(wait)
        for model in models:
            url = os.getenv("LLM_BASE_URL") or GEMINI_URL.format(model=model)
            try:
                response = _post_gemini(url, body, transport)
            except httpx.ConnectError as error:  # no route to Google at all
                raise LLMError(f"Cannot connect to Gemini - check the internet connection ({error})") from error
            except httpx.TransportError as error:  # timeout or lost connection: try the next model
                last_error = f"Gemini ({model}): {type(error).__name__}"
                _log(f"{last_error} - switching model")
                continue
            if response.status_code == 200:
                if model != model_chain()[0] or round_number:
                    _log(f"answered by {model}")
                return from_gemini_response(response.json())
            last_error = f"Gemini {response.status_code} ({model}): {_error_text(response)}"
            if response.status_code in SKIP_STATUS:
                _unavailable[model] = "not found"
                _log(f"model {model} not found - skipping it")
            elif response.status_code == 429 and _daily_quota_used_up(last_error):
                _unavailable[model] = "daily quota used up"
                _log(f"daily quota of {model} is used up - switching model")
            elif response.status_code in RETRY_STATUS:
                _log(f"{model} is busy ({response.status_code}) - switching model")
            else:
                raise LLMError(last_error)
    if not [m for m in model_chain() if m not in _unavailable]:
        reasons = ", ".join(f"{m}: {r}" for m, r in _unavailable.items())
        raise LLMError(f"No model can answer right now ({reasons}). "
                       "Free quotas reset once a day; try again later. Last error: " + last_error)
    raise LLMError(last_error + " (all models were busy, tried several rounds)")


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
