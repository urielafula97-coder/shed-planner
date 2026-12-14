# Shed Planner (יועץ המחסן)

An AI assistant that plans the shopping list for an insulated-panel garden shed,
so a private DIY builder can buy the right materials once, split by construction
stage, and stay within budget.

- Course project: AI-Based Solution Development (Dr. Meir Goldenberg).
- Design documents: [`design/`](design/) (big vision, MVP, scenarios, modules).

## How it works

| Part | Technique |
| --- | --- |
| Understanding the free-text description, asking clarifying questions | LLM, multi-turn conversation |
| Computing quantities, bars, packs, cost per stage | Ordinary code (`calculator.py`), called by the LLM as a tool |
| Permit-exemption check (area, height) | Ordinary code (`regulations.py`), part of the tool result |
| Installation, safety and permit answers | Keyword retrieval over a fixed guide (`guide.py`), called as a tool |
| Bounded agent loop (max 4 tool rounds per message) | `assistant.py` |

The fixed knowledge lives in [`knowledge/`](knowledge/):
`catalog.json` (items, sale units, **estimated** prices), `rules.json`
(installation rules) and `guide_he.md` (installation, safety and permit guide).
To use real prices, edit `catalog.json`. No code change is needed.

## Run

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Copy `.env.example` to `.env` and put an API key in `LLM_API_KEY`.
   The default provider is the native Google Gemini API (free key from Google AI Studio;
   works with the new keys that start with `AQ.`). For a Chat Completions provider such as
   OpenAI, set `LLM_PROVIDER=openai`, `LLM_MODEL` and, if needed, `LLM_BASE_URL`.
   Check the connection with `uv run shed-planner-check`.
3. Run:

```bash
uv sync
uv run shed-planner
```

Open the address that is printed (usually http://127.0.0.1:7860).
The "manual calculator" tab works without an API key.

## Tests and evaluation

```bash
uv run pytest                         # calculator, regulations, guide search, agent loop (fake LLM)
uv run python evals/run_eval.py       # real LLM: does it extract the right spec? (needs a key)
```
