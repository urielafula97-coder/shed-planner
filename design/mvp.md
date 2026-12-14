# Shed Planner: MVP

**Pain:** a private person building an insulated-panel garden shed does not know
exactly what to buy. They under-buy and lose days on extra trips to the store, or
over-buy and exceed the budget. Small items (profiles, flashings, screws,
sealant) are the ones most often forgotten.

**Product:** a conversational assistant for one project type: a garden shed made
of insulated (sandwich) panels, with a floor, a door and windows, without a
foundation. The user describes the shed in free text. The assistant asks
clarifying questions until the specification is complete, then produces a
shopping list split by construction stage, with quantities rounded to the units
the store sells and an estimated cost. Quantities are always computed by
deterministic code from a fixed catalog and fixed installation rules, never
guessed by the LLM. The assistant also warns about permit limits and answers
installation and safety questions from a fixed installation guide.

| Feature | Technique |
| --- | --- |
| Understanding a free-text description of the shed | LLM call, structured output |
| Asking clarifying questions until the specification is complete | Multi-turn conversation, agent loop |
| Validating the specification (dimensions, door fits in wall) | Ordinary code (not AI) |
| Computing quantities, rounding to sale units, cutting bars, cost | Ordinary code (not AI), called as a tool |
| Checking permit-exemption limits (area, height) | Ordinary code (not AI), called as a tool |
| Answering installation, safety and permit questions from the fixed guide | Retrieval as a tool (keyword search), LLM call |
| Explaining the list and why each item is needed | LLM call |

**Why not just ChatGPT?** ChatGPT cannot guarantee the result: it makes arithmetic
mistakes and does not know the installation rules or the units actually sold.
Here every number comes from code that can be tested, the catalog and rules are
fixed and editable, and the result is a structured list that can be exported and
split into stages.

**Not in the MVP:** sketches and photos, purchase tracking, cutting plan for
panels, other project types, supplier integration.
