"""Evaluation of the LLM part on fixed cases (needs LLM_API_KEY in .env).

Run:  uv run python evals/run_eval.py
For each case it plays the user's messages, then checks:
- whether a shopping list was computed (expect_list),
- that the specification the LLM extracted matches (expect_spec),
- that the reply mentions something (expect_reply_contains).
"""

import json
import sys
from pathlib import Path

from shed_planner import llm
from shed_planner.assistant import Assistant


def check_case(case: dict) -> tuple[list[str], str]:
    assistant = Assistant()
    reply = ""
    for message in case["messages"]:
        reply = assistant.send(message)

    problems: list[str] = []
    has_list = assistant.last_list is not None
    if has_list != case["expect_list"]:
        problems.append(f"expected list={case['expect_list']}, got {has_list}")
    if has_list and "expect_spec" in case:
        spec = assistant.last_list.spec
        actual = spec.model_dump() | {"windows_count": len(spec.windows)}
        for key, value in case["expect_spec"].items():
            if actual[key] != value:
                problems.append(f"{key}: expected {value}, got {actual[key]}")
    if "expect_reply_contains" in case and case["expect_reply_contains"] not in reply:
        problems.append(f"reply does not mention '{case['expect_reply_contains']}'")
    return problems, reply


def main() -> int:
    if not llm.is_configured():
        print("Set LLM_API_KEY in .env first.")
        return 1
    cases = json.loads((Path(__file__).parent / "cases.json").read_text(encoding="utf-8"))
    passed = 0
    for case in cases:
        problems, reply = check_case(case)
        status = "PASS" if not problems else "FAIL"
        passed += not problems
        print(f"[{status}] {case['name']}")
        for problem in problems:
            print(f"    - {problem}")
        print(f"    last reply: {reply[:200]!r}")
    print(f"\n{passed}/{len(cases)} cases passed")
    return 0 if passed == len(cases) else 2


if __name__ == "__main__":
    sys.exit(main())
