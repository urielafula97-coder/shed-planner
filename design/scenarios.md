# Scenarios

## 1. Get a shopping list from a free-text description

**User:** a private person planning a garden shed.
**Trigger:** they decided to build the shed and want to know what to buy.
**Steps:** they describe the shed in one free-text message. The assistant asks
clarifying questions about anything missing. When the specification is complete,
the assistant computes the list.
**Result:** a shopping list split by stage, with quantities, units and an
estimated cost, plus permit warnings if relevant.

| Free-text input | Expected specification | Expected result |
| --- | --- | --- |
| "I want a shed 2 by 3 meters, 2.1 meters high, one door and one small window, with a wooden floor" | width 3, depth 2, height 2.1, single door, one 60x60 window, OSB floor | List with 5 stages. Area 6 m², within the area limit; total height about 2.27 m, allowed only as a sloped roof (warning). |
| "Shed 3 by 2, exactly 2 meters high, one door" | height 2.0 | The calculator rejects it: a 2.0 m door needs a 2.05 m wall. The assistant explains and asks for a new height. |
| "Small shed for garden tools, 1.5 x 1.5" | width 1.5, depth 1.5, missing: height, door, windows, floor | The assistant asks about height, door, windows and floor before computing. |
| "Shed 3 x 3 meters, 2.5 high, double door, no windows, it stands on an existing concrete slab" | width 3, depth 3, height 2.5, double door, no windows, no floor | List with 4 stages (no floor). Warnings: area above 6 m² and height above the limit, a permit is needed. |

## 2. Ask an installation or safety question

**User:** the same person, during planning.
**Trigger:** they are unsure about something, for example how to cut a panel.
**Steps:** they ask in free text.
**Result:** an answer grounded in the fixed installation guide, citing the section.

| Question | Expected guide section |
| --- | --- |
| "How do I cut a panel?" | Cutting panels (no angle grinder) |
| "Do I need a permit?" | Permit exemption |
| "What is the order of works?" | Installation stages |

## 3. Manual calculator (no AI)

**User:** the same person, when no AI key is configured or they prefer a form.
**Trigger:** they already know the exact dimensions.
**Steps:** they fill in a form.
**Result:** the same shopping list as in scenario 1.
