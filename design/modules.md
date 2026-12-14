# Modules

Code lives in `src/shed_planner/`. Fixed knowledge lives in `knowledge/`.
Modules used by scenario 1 are marked with (S1).

| Module | Responsibility |
| --- | --- |
| `models.py` (S1) | Shared types: `ShedSpec`, `ShoppingLine`, `ShoppingList`. No logic. |
| `catalog.py` (S1) | Loads the fixed catalog (`knowledge/catalog.json`) and rules (`knowledge/rules.json`). |
| `calculator.py` (S1) | Ordinary code. Validates a `ShedSpec` and computes a `ShoppingList`. |
| `regulations.py` (S1) | Ordinary code. Checks permit-exemption limits and returns warnings. |
| `guide.py` | Ordinary code. Keyword search over the fixed installation guide (`knowledge/guide_he.md`). |
| `llm.py` (S1) | The only module that talks to the LLM provider. Reads settings from `.env`. Speaks the Chat Completions format to the rest of the code; by default converts it to the native Gemini API (new "AQ." keys are rejected by Gemini's OpenAI-compatible endpoint). |
| `assistant.py` (S1) | Conversation state, system prompt, tool definitions and the bounded agent loop. |
| `app.py` (S1) | Gradio user interface. Knows nothing about the LLM except `Assistant`. |

## How information flows in scenario 1

1. `app.py` sends the user's message to `Assistant.send(message)`.
2. `Assistant` adds it to the history and calls `llm.chat(messages, tools)`.
3. The LLM either asks a clarifying question (text) or requests the tool
   `calculate_shopping_list` with a specification.
4. `Assistant` validates the arguments into a `ShedSpec`, calls
   `calculator.calculate(spec)`, which calls `regulations.check(spec)`.
5. The tool result (or validation errors) goes back to the LLM, which writes a
   short summary. The loop stops after at most `MAX_TOOL_ROUNDS` tool rounds.
6. `app.py` shows the summary in the chat and the `ShoppingList` (taken from the
   calculator, not from the LLM text) in a table.

## Interfaces

```python
# models.py
class ShedSpec(BaseModel): width_m, depth_m, height_m, roof_slope_percent,
    panel_thickness_cm, door, windows, floor, panel_preference, include_safety_gear,
    experience   # beginner / experienced: chooses the waste level
class ShoppingLine(BaseModel): stage, item_id, name, net_quantity, quantity,
    unit, waste_percent, unit_price, total_price, note, check_on_purchase
class ShoppingList(BaseModel): spec, lines, stage_totals, total_price,
    warnings, panel_plan, panel_cost_by_preference, cost_by_experience   # panel_plan = PanelCut: which stock lengths to buy and how to cut

# calculator.py
def validate(spec: ShedSpec) -> list[str]            # empty list = valid
def calculate(spec: ShedSpec) -> ShoppingList         # raises SpecError if invalid

# regulations.py
def check(spec: ShedSpec) -> list[str]                # human-readable warnings

# guide.py
def search(query: str, k: int = 3) -> list[GuideSection]

# llm.py
def chat(messages: list[dict], tools: list[dict] | None) -> ChatCompletionMessage
def is_configured() -> bool

# assistant.py
class Assistant:
    def send(self, user_message: str) -> str           # assistant's reply text
    last_list: ShoppingList | None                    # latest computed list
```
