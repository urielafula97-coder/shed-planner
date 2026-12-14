"""Run every edge case in evals/edge_cases.json against the real LLM and save
the full conversations to evals/edge_results.md, for review.

Run:  uv run python evals/run_edge_cases.py          (all cases)
      uv run python evals/run_edge_cases.py 8 23     (only these ids)
Each case starts a new conversation. Needs LLM_API_KEY in .env.
"""

import json
import sys
import time
from pathlib import Path

from shed_planner import llm
from shed_planner.assistant import Assistant

HERE = Path(__file__).parent
PAUSE_SECONDS = 4  # between cases, to stay under the free tier's rate limit


def run_case(case: dict) -> list[str]:
    assistant = Assistant()
    lines = [f"## Case {case['id']}", ""]
    for message in case["messages"]:
        lines.append(f"**User:** {message}")
        lines.append("")
        try:
            reply = assistant.send(message)
        except Exception as error:
            reply = f"ERROR: {error}"
        lines.append(f"**Agent:** {reply}")
        lines.append("")
        tools = [m["tool_calls"][0]["function"]["name"] for m in assistant.messages
                 if m.get("role") == "assistant" and m.get("tool_calls")]
        lines.append(f"_tools called so far: {', '.join(tools) or 'none'}_")
        lines.append("")
    result = assistant.last_list
    if result:
        spec = result.spec.model_dump()
        lines.append(f"_computed list: total {result.total_price:,.0f} ILS; spec {json.dumps(spec, ensure_ascii=False)}_")
    else:
        lines.append("_computed list: none_")
    lines.append("")
    return lines


def main() -> int:
    if not llm.is_configured():
        print("Set LLM_API_KEY in .env first.")
        return 1
    cases = json.loads((HERE / "edge_cases.json").read_text(encoding="utf-8"))
    wanted = {int(a) for a in sys.argv[1:]}
    if wanted:
        cases = [c for c in cases if c["id"] in wanted]
    output = [f"# Edge case results ({time.strftime('%Y-%m-%d %H:%M')}, model {llm.model_name()})", ""]
    for n, case in enumerate(cases, 1):
        print(f"case {case['id']} ({n}/{len(cases)})...", flush=True)
        output += run_case(case)
        (HERE / "edge_results.md").write_text("\n".join(output), encoding="utf-8")
        time.sleep(PAUSE_SECONDS)
    print(f"done: {HERE / 'edge_results.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
