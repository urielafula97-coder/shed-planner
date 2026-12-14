"""The only module that talks to the LLM provider.

Uses the Chat Completions API through the `openai` library, so any compatible
provider works. The default is Google Gemini, which has a free tier.
Settings come from the `.env` file (see `.env.example`).
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-flash-latest"


def is_configured() -> bool:
    """True if an API key is available."""
    return bool(os.getenv("LLM_API_KEY"))


def model_name() -> str:
    return os.getenv("LLM_MODEL", DEFAULT_MODEL)


_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL),
        )
    return _client


def chat(messages: list[dict], tools: list[dict] | None = None):
    """Send the conversation to the LLM and return the assistant message
    (an object with `.content` and `.tool_calls`)."""
    kwargs: dict = {"model": model_name(), "messages": messages, "temperature": 0.2}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    response = _get_client().chat.completions.create(**kwargs)
    return response.choices[0].message
