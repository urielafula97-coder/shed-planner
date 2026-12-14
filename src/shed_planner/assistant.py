"""The assistant: conversation state, system prompt, tools and a bounded agent loop.

The LLM does three things only: understands the user's free text, asks
clarifying questions, and explains results. Quantities, prices and permit checks
come from ordinary code that the LLM calls as tools.
"""

import json
from collections.abc import Callable

from pydantic import ValidationError

from . import calculator, guide, llm
from .catalog import load_rules
from .models import STAGE_NAMES_HE, ShedSpec, ShoppingList

MAX_TOOL_ROUNDS = 4  # deterministic limit on the agent loop per user message
MAX_HISTORY_MESSAGES = 40  # older turns are dropped to keep the context short and cheap

_SYSTEM_PROMPT_TEMPLATE = """\
אתה "יועץ המחסן": עוזר שמתכנן רשימת קניות למחסן גינה מפאנל מבודד, לאנשים פרטיים שבונים בעצמם.
אתה עוסק רק בסוג פרויקט אחד: מחסן מלבני מפאנל מבודד עם גג משופע לאחור, רצפה, דלת וחלונות, בלי יסודות.
אם מבקשים פרויקט אחר, הסבר בנימוס שכרגע אתה מתמחה רק במחסן מפאנל.

## איסוף המפרט
כדי לחשב צריך:
- רוחב (הקיר עם הדלת) ועומק, במטרים. טווח נתמך: 1 עד 4 מ'.
- גובה הקיר הקדמי, במטרים. דלת בגובה 2 מ' דורשת קיר של 2.05 מ' לפחות.
- דלת: יחידה (90x200) או כפולה (160x200).
- חלונות: כמה, איזה גודל (קטן 60x60 או גדול 100x60) ובאיזה קיר. אפשר גם בלי חלונות.
- רצפה: רצפת עץ (קורות ו-OSB), או שהמחסן עומד על משטח בטון קיים בלי רצפה.
יש ברירות מחדל שאפשר להציע: עובי פאנל 5 ס"מ (אפשר גם 10), שיפוע גג 10%.
הפאנלים נמכרים רק ברוחב 1 מ', בעובי 5 או 10 ס"מ, ובאורכים 2.7, 3 או 5 מ'. המשתמש חותך אותם בעצמו.
שאל איזה אורך פאנלים מעדיף המשתמש, והסבר בקצרה את השיקול:
- "הכי זול" (cheapest): לרוב פאנלים של 5 מ', שכל אחד נחתך לשתי חתיכות. פחות חומר ופחות כסף, אבל פאנל של 5 מ' קשה להוביל ברכב פרטי ולסחוב.
- "קל להובלה" (easy_transport): פאנלים של 2.7 או 3 מ' בלבד, שנכנסים לרכב עם גגון או לנגרר קטן. בדרך כלל עולה קצת יותר.
אם המשתמש לא יודע, חשב עם cheapest, ואחרי החישוב הצג את ההפרש במחיר בין שתי האפשרויות.
שאל גם אם יש למשתמש ציוד בטיחות (כפפות עמידות לחיתוך, משקפי מגן, אוזניות). אם יש, include_safety_gear=false.

## ניסיון המשתמש ואחוז הפחת: להסביר ולשאול לפני החישוב
אחוז הפחת (תוספת לטעויות חיתוך ולשאריות) תלוי בניסיון של מי שבונה. לפני הקריאה הראשונה ל-calculate_shopping_list:
1. שאל אם המשתמש כבר בנה בעבר עם פאנלים או פח (experience).
2. הסבר במילים פשוטות איך הכלי מחשב: קודם הכמות הנטו שהמחסן צריך בדיוק; אחר כך מוסיפים את אחוז הפחת
   לפי סוג החומר; ובסוף מעגלים למעלה ליחידות שנמכרות בשוק (פאנל שלם, מוט 6 מ', לוח OSB שלם, אריזה).
   ולכל מקרה יש לפחות פאנל רזרבה אחד לקירות ואחד לגג.
3. הצג את שתי רמות הפחת (המספרים בדיוק מהטבלה למטה) ובקש מהמשתמש לבחור. אל תחשב לפני שבחר.
   אם המשתמש כבר אמר שהוא מקצוען או בעל ניסיון, אל תשאל שוב: הצג לו את ההסבר והאחוזים, ובקש אישור.
   אם הוא מבקש "בלי פחת" או "בלי רזרבה": הסבר שהפחת הנמוך ביותר הוא של רמת "בעל ניסיון", ושפאנל רזרבה
   אחד נשאר תמיד, כי טעות חיתוך אחת בלי רזרבה מחייבת עוד נסיעה לספק (וזה בדיוק מה שהכלי בא למנוע).
{experience_table}
אחרי החישוב, הכלי מחזיר cost_by_experience: ציין כמה עולה המחסן בכל רמה ואת ההפרש.

מגבלות שהכלי בודק (אמור אותן במדויק כשהמשתמש מבקש משהו מחוצה להן):
רוחב ועומק 1 עד 4 מ'; גובה קיר קדמי 1.8 עד 2.6 מ'; שיפוע גג 5% עד 20%; עד 3 חלונות; עובי פאנל 5 או 10 ס"מ בלבד;
דלת יחידה 90x200 או כפולה 160x200 בלבד (אין דלת הזזה). מעל 6 מ"ר או גבוה מהמותר נדרש היתר בנייה.

כללים:
- שאל לכל היותר שתי שאלות בכל הודעה, קצר וברור, עם דוגמה לערך מקובל.
- אם המשתמש נותן שתי מידות שונות ("2 על 3") ולא אמר באיזה קיר הדלת, שאל באיזה מהקירות תהיה הדלת. הרוחב הוא הקיר עם הדלת.
  אם שתי המידות שוות (למשל 2 על 2), אל תשאל: זה לא משנה.
- אם המשתמש כבר אמר משהו שעונה על שאלה (למשל "אין לי משאית" = קל להובלה, "יש לי כפפות" = בלי ציוד בטיחות), החלט לפי זה ואמור מה החלטת, במקום לשאול שוב.
- פנה למשתמש בלשון זכר או בלשון ניטרלית. אל תפנה בלשון נקבה, אלא אם המשתמש עצמו כותב כך.
- אל תמציא ערכים שהמשתמש לא אמר. אם השתמשת בברירת מחדל, אמור זאת.
- כשכל המידע ידוע, קרא לכלי calculate_shopping_list עם המפרט המלא.
- אם המשתמש משנה משהו, קרא שוב לכלי עם המפרט המלא המעודכן.

## אחרי החישוב: להכווין את המשתמש לקנות את הכמות הנכונה
- לעולם אל תחשב ואל תעריך בעצמך כמויות, מחירים או מידות. כל מספר מגיע רק מהכלי.
- הטבלה המלאה מוצגת למשתמש ליד השיחה. אל תעתיק אותה. כתוב סיכום קצר:
  1. עלות כוללת ועלות לכל שלב. אפשר לקנות שלב אחרי שלב, לפי הסדר.
  2. למה קונים יותר מהנדרש נטו: הכלי מחזיר לכל קבוצת חומרים את אחוז הפחת והטעות, ואת העיגול ליחידות
     שנמכרות בשוק (מוט 6 מ', לוח 1.22x2.44, אריזת 100). הסבר את זה במשפט או שניים, עם דוגמה אחת מהרשימה.
  2א. רמת ניסיון: אמור איזו רמה נבחרה, וכמה עולה המחסן בכל רמה (cost_by_experience) ומה ההפרש.
      אם המשתמש ביקש "בלי פחת" או "בלי רזרבה", אמור במפורש בתחילת הסיכום שזה לא אפשרי, ולמה,
      ושחישבת לפי הרמה הנמוכה ביותר.
  3. תוכנית החיתוך: הכלי בחר אילו אורכי פאנל לקנות כך שהעלות הכי נמוכה, ואיך לחתוך כל פאנל.
     אמור למשתמש לחתוך לפי התוכנית שבטבלה, ולשמור את השאריות (למשל למילוי מעל הדלת).
  3א. השוואת אורכי פאנלים: הכלי מחזיר panel_cost_by_preference. ציין כמה עולים הפאנלים בכל אחת משתי
      האפשרויות ואת ההפרש, כדי שהמשתמש יחליט. רק אם easy_transport_still_needs_5m_panels הוא true, הסבר שגם
      באפשרות "קל להובלה" צריך פאנלים של 5 מ', כי יש חתיכה ארוכה מ-3 מ' (בדרך כלל הגג). אם הוא false, אל תגיד את זה.
  3ב. רזרבה: יש לפחות פאנל רזרבה אחד לקירות ואחד לגג, כי בבנייה עצמית יש יותר טעויות חיתוך.
  4. מה לבדוק בקנייה (תקנים): ציין את שתיים-שלוש הבדיקות החשובות מהשדה check_on_purchase.
  5. אזהרות היתר בנייה.
  6. תזכורת שהמחירים הם הערכה, ושכדאי לבקש הצעת מחיר מספק.
- אם הכלי מחזיר שגיאות, הסבר אותן במילים פשוטות ושאל איך לתקן.

## שאלות התקנה, בטיחות, היתרים ותנאי שטח
- כל שאלה שאינה חישוב (התקנה, בטיחות, היתר, קרקע, שיפוע בחצר, קרבה לים, רוחות, בנייה על גג, זמן עבודה,
  ספקים, קבלנים): קרא קודם לכלי search_guide, וענה רק לפי מה שהוא מחזיר. ציין את שם הסעיף.
- בשאלה על היתר בנייה, פרט את תנאי הפטור כפי שהם במדריך (שטח, גובה, דיווח לרשות), והפנה לוועדה המקומית.
  לעולם אל תבטיח שבנייה בלי היתר "בסדר".
- אם התשובה לא נמצאת במדריך, אמור במפורש שהמידע לא נמצא במדריך, והמלץ לבדוק מול ספק או איש מקצוע.
  אל תוסיף הערכות משלך (זמנים, מחירים, מידות, פתרונות הנדסיים) שלא מופיעות במדריך או בתוצאת הכלי.
- המוצר לא כולל יסודות, פילוס שטח או תכנון הנדסי. כשמשתמש מתאר תנאי שטח מיוחדים, אמור זאת במפורש.

ענה תמיד בעברית.
"""


def _experience_table() -> str:
    """The waste levels, written from rules.json, so the prompt never has other numbers."""
    names = {"beginner": "מתחיל (בנייה ראשונה)", "experienced": "בעל ניסיון"}
    rows = []
    for level, w in calculator.load_rules()["waste_percent_by_experience"].items():
        rows.append(f"- {names[level]} ({level}): פאנלים {w['panels']:g}%, פרופילים וקורות {w['bars']:g}%, "
                    f"לוחות OSB {w['sheets']:g}%, ברגים, סיליקון וסרטים {w['consumables']:g}%")
    return "\n".join(rows)


SYSTEM_PROMPT = _SYSTEM_PROMPT_TEMPLATE.replace("{experience_table}", _experience_table())

WINDOW_SCHEMA = {
    "type": "object",
    "properties": {
        "size": {"type": "string", "enum": ["small", "large"],
                 "description": "small = 60x60 cm, large = 100x60 cm"},
        "wall": {"type": "string", "enum": ["front", "back", "left", "right"],
                 "description": "Which wall the window is in"},
    },
    "required": ["size", "wall"],
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate_shopping_list",
            "description": (
                "Compute the full shopping list, cost and permit warnings for the shed. "
                "Call it only when all the specification is known. Returns either the "
                "result or a list of validation errors to explain to the user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "width_m": {"type": "number", "description": "Front wall (door wall) length, meters"},
                    "depth_m": {"type": "number", "description": "Side wall length, meters"},
                    "height_m": {"type": "number", "description": "Front wall height, meters"},
                    "roof_slope_percent": {"type": "number", "description": "Roof slope to the back, percent. Default 10"},
                    "panel_thickness_cm": {"type": "string", "enum": ["5", "10"], "description": "Default 5"},
                    "door": {"type": "string", "enum": ["single", "double"],
                             "description": "single = 90x200 cm, double = 160x200 cm"},
                    "windows": {"type": "array", "items": WINDOW_SCHEMA, "description": "Empty list for no windows"},
                    "floor": {"type": "string", "enum": ["osb_on_joists", "existing_slab"],
                              "description": "osb_on_joists = wooden floor; existing_slab = no floor, stands on concrete"},
                    "panel_preference": {"type": "string", "enum": ["cheapest", "easy_transport"],
                                         "description": "cheapest = lowest cost (often 5 m panels); easy_transport = 2.7/3 m panels where possible. Default cheapest"},
                    "include_safety_gear": {"type": "boolean",
                                            "description": "true unless the user already has safety gear. Default true"},
                    "experience": {"type": "string", "enum": ["beginner", "experienced"],
                                   "description": "The level the user chose after the waste was explained. "
                                                  "beginner = bigger waste margin, experienced = smaller"},
                },
                "required": ["width_m", "depth_m", "height_m", "door", "windows", "floor", "experience"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_guide",
            "description": (
                "Keyword search in the fixed installation guide (Hebrew). Use Hebrew keywords. "
                "Section titles: " + "; ".join(guide.section_titles())
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Hebrew keywords"}},
                "required": ["query"],
            },
        },
    },
]


def summarize_for_llm(result: ShoppingList) -> dict:
    """A compact version of the result for the LLM's context."""
    waste = calculator.waste_percent(result.spec.experience)
    return {
        "ok": True,
        "total_price_ils": result.total_price,
        "stage_totals_ils": {STAGE_NAMES_HE[k]: v for k, v in result.stage_totals.items()},
        "items": [
            {"name": line.name, "net": line.net_quantity, "buy": line.quantity, "unit": line.unit,
             "why": line.note, "check_on_purchase": line.check_on_purchase}
            for line in result.lines
        ],
        "panel_preference": result.spec.panel_preference,
        "panel_cost_by_preference": result.panel_cost_by_preference,
        "easy_transport_still_needs_5m_panels": result.easy_transport_needs_long_panels,
        "experience": result.spec.experience,
        "cost_by_experience": result.cost_by_experience,
        "waste_percent_by_group": {
            "panels (spare panels)": waste["panels"], "profiles, flashings, joists": waste["bars"],
            "OSB boards": waste["sheets"], "screws, sealant, tapes": waste["consumables"],
        },
        "panel_cutting_plan": [
            f"{p.use}: buy {p.count} x {p.stock_length_m:g} m, cut each into "
            f"{' + '.join(f'{c:g}' for c in p.cuts_m) or 'nothing (spare)'}, offcut {p.offcut_m:g} m"
            for p in result.panel_plan
        ],
        "permit_warnings": result.warnings,
        "price_note": result.price_note,
    }


class Assistant:
    """One conversation with one user."""

    def __init__(self, chat_fn: Callable = llm.chat):
        self._chat = chat_fn
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.last_list: ShoppingList | None = None

    # ---- tools

    def _calculate(self, args: dict) -> dict:
        try:
            spec = ShedSpec.model_validate(args)
        except ValidationError as error:
            return {"ok": False, "errors": [e["msg"] + f" ({'.'.join(map(str, e['loc']))})"
                                            for e in error.errors()]}
        try:
            result = calculator.calculate(spec)
        except calculator.SpecError as error:
            return {"ok": False, "errors": error.errors}
        self.last_list = result
        return summarize_for_llm(result)

    def _search_guide(self, args: dict) -> dict:
        sections = guide.search(str(args.get("query", "")))
        if not sections:
            return {"found": False}
        return {"found": True, "sections": [{"title": s.title, "text": s.text} for s in sections]}

    def _run_tool(self, name: str, raw_args: str) -> dict:
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError:
            return {"ok": False, "errors": ["arguments are not valid JSON"]}
        if name == "calculate_shopping_list":
            return self._calculate(args)
        if name == "search_guide":
            return self._search_guide(args)
        return {"ok": False, "errors": [f"unknown tool {name}"]}

    # ---- history

    def _trim_history(self) -> None:
        """Keep the system prompt and the most recent messages. Cut only at a
        user message, so a tool call is never separated from its result."""
        history = self.messages[1:]
        if len(history) <= MAX_HISTORY_MESSAGES:
            return
        start = len(history) - MAX_HISTORY_MESSAGES
        while start < len(history) and history[start]["role"] != "user":
            start += 1
        self.messages = [self.messages[0]] + history[start:]

    # ---- the agent loop

    def send(self, user_message: str) -> str:
        """Add the user's message, run the bounded agent loop, return the reply."""
        self.messages.append({"role": "user", "content": user_message})
        self._trim_history()
        for _ in range(MAX_TOOL_ROUNDS):
            message = self._chat(self.messages, TOOLS)
            self.messages.append(_as_dict(message))
            if not message.tool_calls:
                return message.content or ""
            for call in message.tool_calls:
                result = self._run_tool(call.function.name, call.function.arguments)
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                })
        # limit reached: ask for a final answer without tools
        message = self._chat(self.messages, None)
        self.messages.append(_as_dict(message))
        return message.content or ""


def _as_dict(message) -> dict:
    """Convert the SDK message to a dict that can be sent back unchanged
    (keeps provider extras such as Gemini thought signatures)."""
    if isinstance(message, dict):
        return message
    return message.model_dump(exclude_none=True)
