"""Tests for the agent loop with a fake LLM, so no API key is needed."""

import json
from types import SimpleNamespace

from shed_planner import guide
from shed_planner.assistant import MAX_HISTORY_MESSAGES, MAX_TOOL_ROUNDS, Assistant


def text(content):
    dump = {"role": "assistant", "content": content}
    return SimpleNamespace(content=content, tool_calls=None, model_dump=lambda **_: dump)


def tool_call(name, args, call_id="call_1"):
    call = SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    dump = {"role": "assistant", "tool_calls": [{"id": call_id, "type": "function",
                                                  "function": {"name": name, "arguments": json.dumps(args)}}]}
    return SimpleNamespace(content=None, tool_calls=[call], model_dump=lambda **_: dump)


class FakeLLM:
    """Returns scripted messages in order and records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, messages, tools):
        self.calls.append(list(messages))
        return self.replies.pop(0)


SPEC = {"width_m": 3, "depth_m": 2, "height_m": 2.1, "door": "single",
        "windows": [{"size": "small", "wall": "left"}], "floor": "osb_on_joists"}


def test_clarifying_question_needs_no_tool():
    fake = FakeLLM(text("מה הגובה?"))
    assistant = Assistant(chat_fn=fake)
    assert assistant.send("מחסן 1.5 על 1.5") == "מה הגובה?"
    assert assistant.last_list is None


def test_tool_call_computes_list_with_code():
    fake = FakeLLM(tool_call("calculate_shopping_list", SPEC), text("הנה הסיכום"))
    assistant = Assistant(chat_fn=fake)
    assert assistant.send("מחסן 2 על 3") == "הנה הסיכום"
    assert assistant.last_list is not None and assistant.last_list.total_price > 0
    tool_message = fake.calls[1][-1]
    assert tool_message["role"] == "tool" and json.loads(tool_message["content"])["ok"] is True


def test_invalid_spec_returns_errors_to_llm():
    bad = SPEC | {"height_m": 2.0}
    fake = FakeLLM(tool_call("calculate_shopping_list", bad), text("צריך להגביה"))
    assistant = Assistant(chat_fn=fake)
    assistant.send("גובה 2")
    result = json.loads(fake.calls[1][-1]["content"])
    assert result["ok"] is False and any("2.05" in e for e in result["errors"])
    assert assistant.last_list is None


def test_conversation_history_is_kept():
    fake = FakeLLM(text("מה הגובה?"), text("ומה עם הדלת?"))
    assistant = Assistant(chat_fn=fake)
    assistant.send("מחסן 2 על 2")
    assistant.send("2.1")
    sent = fake.calls[1]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]


def test_agent_loop_is_bounded():
    replies = [tool_call("search_guide", {"query": "בטיחות"}) for _ in range(MAX_TOOL_ROUNDS)]
    fake = FakeLLM(*replies, text("סוף"))
    assert Assistant(chat_fn=fake).send("שאלה") == "סוף"
    assert len(fake.calls) == MAX_TOOL_ROUNDS + 1


def test_guide_search_finds_right_sections():
    assert guide.search("איך חותכים פאנל")[0].title == "חיתוך פאנלים: איך חותכים, במה, ולמה לא במשחזת"
    assert guide.search("צריך היתר")[0].title == "פטור מהיתר בנייה"
    assert guide.search("בטיחות")[0].title == "בטיחות"
    assert guide.search("תקן לחלונות")[0].title == "תקנים ובדיקות בקנייה"
    assert guide.search("כמה פחת להוסיף")[0].title == "פחת ומרווח טעות"
    assert guide.search("קרקע בוצית")[0].title == "קרקע בוצית או לא יציבה"
    # edge case 21: "רוח" must not match inside "רוחב", "ים" not inside plural endings
    top = [s.title for s in guide.search("אני גר ליד הים, יש רוחות חזקות ומלח")]
    assert top[:2] == ["מחסן ליד הים: מלח וחלודה", "אזור עם רוחות חזקות"] or \
        top[:2] == ["אזור עם רוחות חזקות", "מחסן ליד הים: מלח וחלודה"]
    assert guide.search("מחסן על הגג של הבניין")[0].title == "מחסן על גג של בניין"
    assert guide.search("החצר בשיפוע")[0].title == "חצר בשיפוע או שטח לא ישר"
    assert "מידע שאין במדריך" in [s.title for s in guide.search("כמה זמן לוקח לבנות")]


def test_long_history_is_trimmed_at_a_user_message():
    turns = MAX_HISTORY_MESSAGES  # each turn adds 2 messages
    fake = FakeLLM(*[text(f"תשובה {i}") for i in range(turns)])
    assistant = Assistant(chat_fn=fake)
    for i in range(turns):
        assistant.send(f"הודעה {i}")
    assert assistant.messages[0]["role"] == "system"
    assert assistant.messages[1]["role"] == "user"
    assert len(assistant.messages) - 1 <= MAX_HISTORY_MESSAGES + 1
