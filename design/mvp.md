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
the store sells, a waste margin per material, what to check when buying, and an
estimated cost (base price: 5 cm wall panel, 65 ILS/m2). Quantities are always computed by
deterministic code from a fixed catalog and fixed installation rules, never
guessed by the LLM. The assistant also warns about permit limits and answers
installation and safety questions from a fixed installation guide.

| Feature | Technique |
| --- | --- |
| Understanding a free-text description of the shed | LLM call, structured output |
| Asking clarifying questions until the specification is complete | Multi-turn conversation, agent loop |
| Validating the specification (dimensions, door fits in wall) | Ordinary code (not AI) |
| Computing quantities, rounding to sale units, cutting bars, cost | Ordinary code (not AI), called as a tool |
| Choosing which stock panel lengths to buy (2.7, 3, 5 m) and how to cut them, at the lowest cost | Ordinary code (not AI) |
| Adding a waste and mistake margin per material group, by the user's experience (beginner: panels 5%, bars and boards 10%, consumables 15%; experienced: 3% / 5% / 10%; always at least 1 spare panel), and showing "net" vs "to buy" | Ordinary code (not AI), part of the tool |
| Explaining the calculation and the two waste levels, and asking the user to choose BEFORE calculating | LLM (conversation), numbers taken from rules.json |
| Switching to another Gemini model at once when one is busy or out of daily quota | Ordinary code in llm.py |
| Telling the user what to check when buying (Israeli and European product standards) and adding safety gear | Fixed catalog data (ordinary code); the LLM explains it |
| Checking permit-exemption limits (area, height) | Ordinary code (not AI), called as a tool |
| Answering installation, safety and permit questions from the fixed guide | Retrieval as a tool (keyword search), LLM call |
| Explaining the list and why each item is needed | LLM call |

**Why not just ChatGPT?** ChatGPT cannot guarantee the result: it makes arithmetic
mistakes and does not know the installation rules or the units actually sold.
Here every number comes from code that can be tested, the catalog and rules are
fixed and editable, and the result is a structured list that can be exported and
split into stages.

**Not in the MVP:** sketches and photos, purchase tracking, other project types,
supplier integration.
