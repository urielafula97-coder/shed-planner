"""Gradio user interface. Run with:  uv run shed-planner"""

import csv
import inspect
import tempfile

import gradio as gr

from . import calculator, llm
from .assistant import Assistant
from .catalog import KNOWLEDGE_DIR
from .models import STAGE_NAMES_HE, ShedSpec, ShoppingList, Window

CSS = """
.rtl, .rtl * { direction: rtl; text-align: right; }
footer { display: none !important; }
"""

EXAMPLES = [
    "אני רוצה מחסן 2 על 3 מטר, גובה 2.1, דלת אחת וחלון קטן, עם רצפת עץ",
    "מחסן קטן לכלי גינה, 1.5 על 1.5",
    "מחסן 3 על 3, גובה 2.5, דלת כפולה, בלי חלונות, עומד על משטח בטון קיים",
    "איך חותכים פאנל?",
]

TABLE_HEADERS = ["שלב", "לקנות", "יחידה", "פריט", "נדרש נטו", "סה\"כ ₪", "מחיר ליחידה ₪",
                 "למה הכמות הזו", "מה לבדוק בקנייה"]


# ------------------------------------------------------------ rendering


def render(result: ShoppingList | None):
    """Turn a ShoppingList into the outputs of the right-hand panel."""
    if result is None:
        return "עדיין אין רשימה. תארו את המחסן בשיחה, או מלאו את המחשבון הידני.", [], [], None
    lines = [
        "### סיכום",
        f"**עלות משוערת כוללת: {result.total_price:,.0f} ₪**",
        "",
        *[f"- {STAGE_NAMES_HE[stage]}: {total:,.0f} ₪" for stage, total in result.stage_totals.items()],
        "",
        "### אורך פאנלים: השוואת מחיר",
        *[f"- {'הכי זול' if k == 'cheapest' else 'קל להובלה'}: {v:,.0f} ₪"
          + (" (נבחר)" if k == result.spec.panel_preference else "")
          for k, v in sorted(result.panel_cost_by_preference.items())],
        "",
        "### רמת ניסיון ואחוז פחת: השוואת מחיר כולל",
        *[f"- {'מתחיל' if k == 'beginner' else 'בעל ניסיון'}: {v:,.0f} ₪"
          + (" (נבחר)" if k == result.spec.experience else "")
          for k, v in sorted(result.cost_by_experience.items())],
        "",
        "### היתר בנייה",
        *[f"- {w}" for w in result.warnings],
        "",
        f"_{result.price_note}_",
    ]
    table = [
        [STAGE_NAMES_HE[l.stage].replace("שלב ", ""), f"{l.quantity:g}", l.unit, l.name,
         f"{l.net_quantity:g}", f"{l.total_price:,.0f}", f"{l.unit_price:g}", l.note, l.check_on_purchase]
        for l in result.lines
    ]
    pieces = [[p.use, f"{p.stock_length_m:g}", p.count,
               " + ".join(f"{c:g}" for c in p.cuts_m) or "רזרבה, לא לחתוך", f"{p.offcut_m:g}"]
              for p in result.panel_plan]
    return "\n".join(lines), table, pieces, export_csv(result)


def export_csv(result: ShoppingList) -> str:
    """Write the list to a CSV file that opens correctly in Excel (Hebrew)."""
    file = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False,
                                       encoding="utf-8-sig", newline="", prefix="shed_list_")
    with file:
        writer = csv.writer(file)
        writer.writerow(TABLE_HEADERS)
        for l in result.lines:
            writer.writerow([STAGE_NAMES_HE[l.stage], l.quantity, l.unit, l.name, l.net_quantity,
                             l.total_price, l.unit_price, l.note, l.check_on_purchase])
        writer.writerow([])
        writer.writerow(["סה\"כ", "", "", "", "", result.total_price, "", result.price_note])
    return file.name


# ------------------------------------------------------------ handlers


def on_send(message: str, history: list, assistant: Assistant | None):
    if not message.strip():
        return "", history, assistant, *render(assistant.last_list if assistant else None)
    if assistant is None:
        assistant = Assistant()
    history = history + [{"role": "user", "content": message}]
    if not llm.is_configured():
        reply = ("לא הוגדר מפתח API ל-LLM, ולכן השיחה לא פעילה. "
                 "הגדירו LLM_API_KEY בקובץ .env (ראו README), או השתמשו בלשונית 'מחשבון ידני'.")
    else:
        try:
            reply = assistant.send(message)
        except Exception as error:  # show provider errors instead of crashing
            reply = f"אירעה שגיאה בפנייה למודל: {error}"
    history = history + [{"role": "assistant", "content": reply}]
    return "", history, assistant, *render(assistant.last_list)


def on_reset():
    return [], None, *render(None)


def on_manual(width, depth, height, slope, thickness, door, floor, small, large, safety=True,
              preference="הכי זול", experience="מתחיל"):
    windows = [Window(size="small", wall="left")] * int(small or 0) + \
              [Window(size="large", wall="right")] * int(large or 0)
    spec = ShedSpec(
        width_m=width, depth_m=depth, height_m=height, roof_slope_percent=slope,
        panel_thickness_cm=thickness,
        door="double" if door.startswith("כפולה") else "single",
        floor="existing_slab" if floor.startswith("משטח") else "osb_on_joists",
        windows=windows,
        include_safety_gear=bool(safety),
        panel_preference="easy_transport" if str(preference).startswith("קל") else "cheapest",
        experience="experienced" if str(experience).startswith("בעל") else "beginner",
    )
    try:
        return render(calculator.calculate(spec))
    except calculator.SpecError as error:
        return "### יש לתקן\n" + "\n".join(f"- {e}" for e in error.errors), [], [], None


# ------------------------------------------------------------ layout


def _kwargs_supported(cls, **kwargs) -> dict:
    """Keep only arguments that this Gradio version accepts."""
    params = inspect.signature(cls).parameters
    return {k: v for k, v in kwargs.items() if k in params}


def result_panel():
    summary = gr.Markdown(render(None)[0], elem_classes="rtl")
    table = gr.Dataframe(headers=TABLE_HEADERS, label="רשימת קניות לפי שלבים",
                         wrap=True, interactive=False, elem_classes="rtl")
    pieces = gr.Dataframe(headers=["שימוש", "אורך פאנל לקנייה (מ')", "כמות", "חיתוך מכל פאנל (מ')",
                                   "שארית (מ')"],
                          label="תוכנית חיתוך לפאנלים (רוחב 1 מ'; נמכרים באורכים 2.7, 3, 5 מ')",
                          interactive=False, elem_classes="rtl")
    download = gr.File(label="הורדת הרשימה (CSV לאקסל)")
    return [summary, table, pieces, download]


def build() -> gr.Blocks:
    with gr.Blocks(title="יועץ המחסן", **_kwargs_supported(gr.Blocks, css=CSS)) as demo:
        gr.Markdown(
            "# יועץ המחסן 🛠️\n"
            "תכנון רשימת קניות למחסן גינה מפאנל מבודד: קנייה אחת נכונה, בלי נסיעות חוזרות לחנות.\n\n"
            "הכמויות מחושבות בקוד לפי קטלוג וכללי התקנה קבועים. ה-AI רק מבין את התיאור, שואל שאלות ומסביר.",
            elem_classes="rtl",
        )
        if not llm.is_configured():
            gr.Markdown("⚠️ **לא הוגדר מפתח API.** השיחה לא תפעל עד שתגדירו LLM_API_KEY בקובץ .env. "
                        "המחשבון הידני עובד גם בלי מפתח.", elem_classes="rtl")

        with gr.Tab("שיחה עם היועץ"):
            state = gr.State(None)
            with gr.Row():
                with gr.Column(scale=1):
                    chatbot = gr.Chatbot(
                        label="שיחה", height=480,
                        **_kwargs_supported(gr.Chatbot, type="messages", rtl=True),
                    )
                    box = gr.Textbox(placeholder="תארו את המחסן שאתם רוצים לבנות...",
                                     show_label=False, rtl=True)
                    with gr.Row():
                        send = gr.Button("שליחה", variant="primary")
                        reset = gr.Button("שיחה חדשה")
                    gr.Examples(EXAMPLES, inputs=box, label="דוגמאות")
                with gr.Column(scale=2):
                    chat_outputs = result_panel()
            send.click(on_send, [box, chatbot, state], [box, chatbot, state, *chat_outputs])
            box.submit(on_send, [box, chatbot, state], [box, chatbot, state, *chat_outputs])
            reset.click(on_reset, None, [chatbot, state, *chat_outputs])

        with gr.Tab("מחשבון ידני (בלי AI)"):
            with gr.Row():
                with gr.Column(scale=1):
                    width = gr.Number(3, label="רוחב - הקיר עם הדלת (מ')")
                    depth = gr.Number(2, label="עומק (מ')")
                    height = gr.Number(2.1, label="גובה הקיר הקדמי (מ')")
                    slope = gr.Slider(5, 20, value=10, step=1, label="שיפוע גג (%)")
                    thickness = gr.Radio(["5", "10"], value="5", label="עובי פאנל (ס\"מ)")
                    door = gr.Radio(["יחידה 90x200", "כפולה 160x200"], value="יחידה 90x200", label="דלת")
                    floor = gr.Radio(["רצפת עץ (קורות + OSB)", "משטח בטון קיים, בלי רצפה"],
                                     value="רצפת עץ (קורות + OSB)", label="רצפה")
                    small = gr.Number(1, precision=0, label="חלונות קטנים 60x60")
                    large = gr.Number(0, precision=0, label="חלונות גדולים 100x60")
                    preference = gr.Radio(["הכי זול (לרוב פאנלים של 5 מ')", "קל להובלה (פאנלים של 2.7-3 מ')"],
                                          value="הכי זול (לרוב פאנלים של 5 מ')", label="אורך פאנלים")
                    experience = gr.Radio(["מתחיל (פחת גבוה יותר)", "בעל ניסיון (פחת נמוך יותר)"],
                                          value="מתחיל (פחת גבוה יותר)", label="ניסיון בבנייה עם פאנלים")
                    safety = gr.Checkbox(True, label="להוסיף ציוד בטיחות (כפפות, משקפיים, אוזניות)")
                    calc = gr.Button("חשב רשימת קניות", variant="primary")
                with gr.Column(scale=2):
                    manual_outputs = result_panel()
            calc.click(on_manual, [width, depth, height, slope, thickness, door, floor, small, large, safety, preference, experience],
                       manual_outputs)

        with gr.Tab("מדריך התקנה"):
            gr.Markdown((KNOWLEDGE_DIR / "guide_he.md").read_text(encoding="utf-8"), elem_classes="rtl")
    return demo


def main() -> None:
    demo = build()
    demo.launch(**_kwargs_supported(demo.launch, css=CSS))


if __name__ == "__main__":
    main()
