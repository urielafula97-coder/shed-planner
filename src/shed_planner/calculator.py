"""Ordinary code (not AI): validates a ShedSpec and computes the shopping list.

Every number in the shopping list comes from here, from the fixed catalog and
the fixed rules. The LLM never computes quantities.
"""

import math

from . import regulations
from .catalog import get_item, load_rules, price_source
from .models import (
    STAGE_ORDER,
    PanelCut,
    ShedSpec,
    ShoppingLine,
    ShoppingList,
)

EPS = 1e-9
WALL_NAMES_HE = {"front": "קיר הקדמי", "back": "קיר האחורי", "left": "קיר השמאלי", "right": "קיר הימני"}


class SpecError(ValueError):
    """The specification is invalid. `errors` holds Hebrew messages."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


# ---------------------------------------------------------------- helpers


def ceil_to(value: float, step: float) -> float:
    """Round up to a multiple of step (e.g. panel lengths to 5 cm)."""
    return round(math.ceil(value / step - EPS) * step, 3)


def split_long(pieces: list[float], bar_length: float, overlap: float) -> list[float]:
    """Split pieces longer than a bar into overlapping segments."""
    result: list[float] = []
    for piece in pieces:
        if piece <= bar_length + EPS:
            result.append(piece)
            continue
        count = math.ceil((piece - overlap) / (bar_length - overlap) - EPS)
        # full bars first, then one shorter remainder (less waste than equal parts)
        remainder = piece - (count - 1) * (bar_length - overlap)
        result.extend([bar_length] * (count - 1) + [round(remainder, 3)])
    return result


def bars_needed(pieces: list[float], bar_length: float, kerf: float) -> int:
    """First-fit decreasing: how many bars are needed to cut all pieces."""
    free: list[float] = []
    for piece in sorted(pieces, reverse=True):
        if piece > bar_length + EPS:
            raise ValueError(f"piece {piece} longer than bar {bar_length}")
        for i, space in enumerate(free):
            if piece <= space + EPS:
                free[i] = space - piece - kerf
                break
        else:
            free.append(bar_length - piece - kerf)
    return len(free)


def plan_panel_cuts(pieces: list[float], stocks: list[float], kerf: float) -> list[tuple[float, list[float]]]:
    """Choose which stock panel lengths to buy and how to cut them.

    Panels are priced per m2, so the cheapest plan is the one with the least
    total length bought. For each stock length L we cut all pieces from L-long
    panels (first-fit decreasing), then shrink every panel to the shortest
    stock length that still holds its pieces. The plan with the smallest total
    length wins; ties go to fewer panels (less to carry).
    Returns [(stock_length, [cut lengths]), ...]."""
    best: list[tuple[float, list[float]]] | None = None
    for main in sorted(stocks):
        if max(pieces) > main + EPS:
            continue
        panels: list[list[float]] = []
        for piece in sorted(pieces, reverse=True):
            for cuts in panels:
                if sum(cuts) + kerf * len(cuts) + piece <= main + EPS:
                    cuts.append(piece)
                    break
            else:
                panels.append([piece])
        plan = []
        for cuts in panels:
            need = sum(cuts) + kerf * (len(cuts) - 1)
            plan.append((min(L for L in stocks if L >= need - EPS), cuts))
        key = (round(sum(L for L, _ in plan), 3), len(plan))
        if best is None or key < (round(sum(L for L, _ in best), 3), len(best)):
            best = plan
    if best is None:
        raise ValueError(f"piece {max(pieces)} m is longer than every stock panel")
    return best


def back_height(spec: ShedSpec) -> float:
    return round(spec.height_m - spec.depth_m * spec.roof_slope_percent / 100, 3)


# ------------------------------------------------------------- validation


def validate(spec: ShedSpec) -> list[str]:
    """Return a list of problems (Hebrew). An empty list means valid."""
    rules = load_rules()
    limits = rules["limits"]
    errors: list[str] = []

    def in_range(value: float, key: str, label: str, unit: str) -> None:
        low, high = limits[key]
        if not low <= value <= high:
            errors.append(f"{label} {value:g}{unit} מחוץ לטווח הנתמך ({low:g}-{high:g}{unit}).")

    in_range(spec.width_m, "width_m", "רוחב", " מ'")
    in_range(spec.depth_m, "depth_m", "עומק", " מ'")
    in_range(spec.height_m, "height_m", "גובה", " מ'")
    in_range(spec.roof_slope_percent, "roof_slope_percent", "שיפוע הגג", "%")

    door = get_item("door_double" if spec.door == "double" else "door_single")
    if spec.height_m < door["height_m"] + 0.05 - EPS:
        errors.append(
            f"הדלת בגובה {door['height_m']:g} מ', ולכן הקיר הקדמי צריך להיות בגובה "
            f"{door['height_m'] + 0.05:.2f} מ' לפחות (כולל משקוף)."
        )
    if door["width_m"] > spec.width_m - 0.3 + EPS:
        errors.append(
            f"הדלת ברוחב {door['width_m']:g} מ' לא נכנסת בקיר קדמי ברוחב {spec.width_m:g} מ' "
            "(צריך לפחות 15 ס\"מ מכל צד)."
        )

    if len(spec.windows) > limits["max_windows"]:
        errors.append(f"אפשר עד {limits['max_windows']} חלונות.")

    wall_lengths = {
        "front": spec.width_m - door["width_m"],
        "back": spec.width_m,
        "left": spec.depth_m,
        "right": spec.depth_m,
    }
    for wall, length in wall_lengths.items():
        used = sum(
            get_item(f"window_{w.size}")["width_m"] for w in spec.windows if w.wall == wall
        )
        if used and used > length - 0.3 + EPS:
            errors.append(f"החלונות ב{WALL_NAMES_HE[wall]} רחבים מדי לקיר הזה.")

    longest = max(rules["panel_stock_lengths_m"])
    roof_len = math.hypot(spec.depth_m, spec.height_m - back_height(spec)) + \
        rules["roof_overhang_front_m"] + rules["roof_overhang_back_m"]
    if roof_len > longest + EPS or spec.height_m > longest + EPS:
        errors.append(f"פאנל הגג או הקיר יוצא ארוך מ-{longest:g} מ', האורך הארוך ביותר שנמכר.")

    if back_height(spec) < 1.6 - EPS:
        errors.append(
            f"הקיר האחורי יוצא נמוך מדי ({back_height(spec):.2f} מ'). "
            "הגדילו את הגובה או הקטינו את שיפוע הגג."
        )
    return errors


# ------------------------------------------------------------ calculation


def waste_percent(experience: str = "beginner") -> dict[str, float]:
    """Waste and mistake margin per waste group, for the user's experience level."""
    return load_rules()["waste_percent_by_experience"][experience]


class _ListBuilder:
    """Collects shopping lines. Turns a NET quantity (what the shed needs) into
    a BUY quantity: net + the waste margin of the item's group, rounded up to
    whole sale units."""

    def __init__(self, experience: str = "beginner") -> None:
        self.waste = waste_percent(experience)
        self.lines: list[ShoppingLine] = []

    def add(self, item_id: str, net: float, note: str = "", buy: float | None = None) -> None:
        """net and buy are in the item's sale unit. buy is computed unless given."""
        if net <= 0:
            return
        item = get_item(item_id)
        percent = self.waste[item["waste_group"]]
        unit_price = item["price"]
        if buy is None:
            buy = math.ceil(net * (1 + percent / 100) - EPS)
        lines_note = note
        if percent and item["waste_group"] not in ("panels", "bars"):
            lines_note = (note + "; " if note else "") + f"כולל {percent:g}% פחת וטעות"
        if item["waste_group"] == "bars" and percent:
            lines_note = note + f"; כולל {percent:g}% פחת על האורך"
        self.lines.append(
            ShoppingLine(
                stage=item["stage"],
                item_id=item_id,
                name=item["name"],
                net_quantity=round(net, 2),
                quantity=round(buy, 2),
                unit=item["unit"],
                waste_percent=percent,
                unit_price=unit_price,
                total_price=round(buy * unit_price, 2),
                note=lines_note,
                check_on_purchase=item.get("check_on_purchase", ""),
            )
        )

    def add_bars(self, item_id: str, pieces: list[float], note: str = "") -> None:
        """Bars (profiles, flashings, joists): net = bars needed to cut all pieces.
        The margin is on LENGTH: buy enough bars to cover the pieces' total length
        plus the waste percent. Leftovers from cutting often already cover it."""
        item = get_item(item_id)
        bar = item["bar_length_m"]
        kerf = load_rules()["saw_kerf_m"]
        pieces = split_long(pieces, bar, load_rules()["flashing_overlap_m"])
        net_bars = bars_needed(pieces, bar, kerf)
        percent = self.waste[item["waste_group"]]
        total = sum(pieces)
        buy = max(net_bars, math.ceil(total * (1 + percent / 100) / bar - EPS))
        note = (note + "; " if note else "") + f"{total:.1f} מ' חתיכות"
        self.add(item_id, net_bars, note, buy=buy)

    def add_panels(self, kind: str, thickness: str, pieces: list[tuple[str, float]], label: str,
                   preference: str = "cheapest") -> list[PanelCut]:
        """Panels are sold in stock lengths and cut on site. Plans the cutting,
        adds one shopping line per stock length, and adds spare panels:
        round(number of stock panels x waste%), of the most used length.
        pieces = [(use, length), ...]. Returns the cutting plan."""
        rules = load_rules()
        item = get_item(f"{kind}_panel_{thickness}")
        cover = rules["panel_cover_width_m"]
        stocks, kerf = rules["panel_stock_lengths_m"], rules["saw_kerf_m"]
        lengths = [length for _, length in pieces]
        if preference == "easy_transport":
            short = [L for L in stocks if L <= rules["easy_transport_max_m"] + EPS]
            fits = [x for x in lengths if x <= max(short) + EPS]
            longer = [x for x in lengths if x > max(short) + EPS]
            plan = (plan_panel_cuts(fits, short, kerf) if fits else []) + \
                   (plan_panel_cuts(longer, stocks, kerf) if longer else [])
        else:
            plan = plan_panel_cuts(lengths, stocks, kerf)
        # group identical (stock, cuts) patterns
        groups: dict[tuple, int] = {}
        for stock, cuts in plan:
            key = (stock, tuple(sorted(cuts, reverse=True)))
            groups[key] = groups.get(key, 0) + 1
        result = [
            PanelCut(use=label, stock_length_m=stock, count=count, cuts_m=list(cuts),
                     offcut_m=round(stock - sum(cuts), 2))
            for (stock, cuts), count in sorted(groups.items(), reverse=True)
        ]
        percent = self.waste["panels"]
        spare_count = max(rules["min_spare_panels"], math.floor(len(plan) * percent / 100 + 0.5))
        counts: dict[float, int] = {}
        for stock, _ in plan:
            counts[stock] = counts.get(stock, 0) + 1
        # a spare replaces one piece: the shortest stock length that fits the longest piece
        spare_length = min(L for L in stocks if L >= max(lengths) - EPS)
        result.append(PanelCut(use=f"רזרבה ל{label} (למקרה של טעות בחיתוך)", stock_length_m=spare_length,
                               count=spare_count, cuts_m=[], offcut_m=spare_length))
        for stock in sorted(set(counts) | {spare_length}, reverse=True):
            net = counts.get(stock, 0)
            buy = net + (spare_count if stock == spare_length else 0)
            price = round(stock * cover * item["price_per_m2"], 2)
            parts = []
            if net:
                parts.append(f"{net} פאנלים לחיתוך לפי תוכנית החיתוך")
            if stock == spare_length:
                parts.append(f"{spare_count} רזרבה ({percent:g}% מ-{len(plan)} פאנלים, "
                             f"ולפחות {rules['min_spare_panels']} בבנייה עצמית)")
            self.lines.append(ShoppingLine(
                stage=item["stage"], item_id=f"{item['id']}@{stock:g}",
                name=f"{item['name']}, אורך {stock:g} מ'", net_quantity=net, quantity=buy,
                unit=item["unit"], waste_percent=percent, unit_price=price,
                total_price=round(buy * price, 2),
                note=" + ".join(parts) + f" ({item['price_per_m2']:g} ₪ למ\"ר)",
                check_on_purchase=item.get("check_on_purchase", ""),
            ))
        return result


def panel_cost(result: "ShoppingList") -> float:
    return round(sum(l.total_price for l in result.lines if "_panel_" in l.item_id), 2)


def calculate(spec: ShedSpec, compare_panels: bool = True) -> ShoppingList:
    """Compute the shopping list. Raises SpecError if the spec is invalid.
    With compare_panels, also prices the panels under the other preference,
    so the user can choose between cheapest and easy transport."""
    errors = validate(spec)
    if errors:
        raise SpecError(errors)

    rules = load_rules()
    cover = rules["panel_cover_width_m"]
    step = rules["panel_length_round_up_m"]
    thickness = spec.panel_thickness_cm
    t_m = float(thickness) / 100

    W, D, H = spec.width_m, spec.depth_m, spec.height_m
    H_back = back_height(spec)
    rise = H - H_back

    out = _ListBuilder(spec.experience)
    add = out.add

    # ---- Before starting: safety gear
    if spec.include_safety_gear:
        for item_id, count in rules["safety_gear"].items():
            add(item_id, count, "לשני אנשים: פאנלים נושאים בשניים" if count == 2 else "")

    # ---- Stage 1: floor
    if spec.floor == "osb_on_joists":
        joist_count = math.floor(W / rules["floor_joist_spacing_m"] + EPS) + 1
        # 2 rim joists along the width; inner joists fit between them (minus 2 x 5 cm)
        joist_pieces = [D - 0.1] * joist_count + [W] * 2
        out.add_bars("joist_5x10", joist_pieces, f"{joist_count} קורות לאורך העומק כל 50 ס\"מ + 2 קורות היקף")
        osb = get_item("osb_18")
        net_sheets = W * D / osb["sheet_area_m2"]
        add("osb_18", net_sheets, f"שטח רצפה {W * D:.2f} מ\"ר")
        add("wood_screw", net_sheets * rules["wood_screws_per_osb_sheet"] / 100)
        pads_per_joist = math.ceil(D / rules["leveling_pad_spacing_m"] - EPS) + 1
        add("leveling_pad", joist_count * pads_per_joist, "רפידה כל 60 ס\"מ מתחת לכל קורה")

    # ---- Stage 2: walls
    side_len = D - 2 * t_m  # side walls sit between front and back walls
    wall_pieces = (
        [("קיר קדמי", ceil_to(H, step))] * math.ceil(W / cover - EPS)
        + [("קיר אחורי", ceil_to(H_back, step))] * math.ceil(W / cover - EPS)
        + [("קיר צד", ceil_to(H, step))] * (2 * math.ceil(side_len / cover - EPS))
    )
    wall_panels = len(wall_pieces)  # wall strips, 1 m wide each
    pref = spec.panel_preference
    panel_plan = out.add_panels("wall", thickness, wall_pieces, "קירות", pref)

    door = get_item("door_double" if spec.door == "double" else "door_single")
    window_items = [get_item(f"window_{w.size}") for w in spec.windows]
    u_pieces = [W, W, side_len, side_len] * 2  # bottom track + top track
    u_pieces += [door["height_m"], door["height_m"], door["width_m"]]
    for w in window_items:
        u_pieces += [w["width_m"], w["width_m"], w["height_m"], w["height_m"]]
    out.add_bars(f"u_profile_{thickness}", u_pieces, "מסילה תחתונה ועליונה בהיקף + מסגרת לפתחים")
    out.add_bars("corner_flashing", [H] * 4, "4 פינות")

    add("panel_screw", wall_panels * rules["wall_screws_per_panel"] / 100)
    perimeter = 2 * (W + D)
    add("anchor", perimeter / rules["anchor_spacing_m"] / 100, "קיבוע המסילה התחתונה לרצפה כל 50 ס\"מ")

    # ---- Stage 3: roof
    roof_width = W + 2 * rules["roof_overhang_side_m"]
    roof_len = ceil_to(
        math.hypot(D, rise) + rules["roof_overhang_front_m"] + rules["roof_overhang_back_m"], step
    )
    roof_n = math.ceil(roof_width / cover - EPS)
    panel_plan += out.add_panels("roof", thickness, [("גג", roof_len)] * roof_n, "גג", pref)

    max_span = rules["max_roof_span_m"][thickness]
    purlins = max(0, math.ceil(D / max_span - EPS) - 1)
    if purlins:
        out.add_bars("purlin_40x40", [W] * purlins,
            f"{purlins} מרישות: העומק גדול מהמפתח המותר ({max_span:g} מ') לפאנל {thickness} ס\"מ")
    supports = 2 + purlins
    add("roof_screw", roof_n * supports * rules["roof_screws_per_panel_per_support"] / 100,
        f"3 ברגים לכל פאנל בכל אחת מ-{supports} נקודות התמיכה")

    out.add_bars("roof_flashing", [roof_width, roof_width, roof_len, roof_len], "היקף הגג")

    # ---- Stage 4: openings
    add(door["id"], 1)
    for size in ("small", "large"):
        add(f"window_{size}", sum(1 for w in spec.windows if w.size == size))

    # ---- Stage 5: sealing
    flashing_length = 4 * H + 2 * roof_width + 2 * roof_len
    add("stitch_screw", flashing_length / rules["stitch_screw_spacing_m"] / 100,
        "בורג כל 45 ס\"מ לאורך הפלשונגים")
    joints = (
        4 * H  # corners
        + 2 * perimeter  # wall-floor and wall-roof joints
        + 2 * door["height_m"] + door["width_m"]
        + sum(2 * (w["width_m"] + w["height_m"]) for w in window_items)
    )
    add("sealant", joints / get_item("sealant")["coverage_m"], f"כ-{joints:.1f} מ' של חיבורים לאיטום")
    if roof_n > 1:
        add("butyl_tape", (roof_n - 1) * roof_len / get_item("butyl_tape")["coverage_m"],
            "חפיפות בין פאנלי הגג")
    add("foam_filler", 2 * roof_width / get_item("foam_filler")["coverage_m"], "קצה קדמי ואחורי של הגג")

    # ---- totals
    lines = sorted(out.lines, key=lambda line: STAGE_ORDER.index(line.stage))
    stage_totals: dict[str, float] = {}
    for line in lines:
        stage_totals[line.stage] = round(stage_totals.get(line.stage, 0) + line.total_price, 2)

    note = (
        "המחירים הם הערכה (פאנל קיר 5 ס\"מ: 65 ₪ למ\"ר, והשאר נגזר ממנו או מוערך). "
        "בקשו הצעת מחיר מספק ועדכנו את knowledge/catalog.json."
        if price_source() == "estimate"
        else "המחירים לפי הקטלוג."
    )
    result = ShoppingList(
        spec=spec,
        lines=lines,
        stage_totals=stage_totals,
        total_price=round(sum(stage_totals.values()), 2),
        warnings=regulations.check(spec),
        panel_plan=panel_plan,
        price_note=note,
    )
    if compare_panels:
        result.cost_by_experience[spec.experience] = result.total_price
        for level in ("beginner", "experienced"):
            if level != spec.experience:
                alt = calculate(spec.model_copy(update={"experience": level}), compare_panels=False)
                result.cost_by_experience[level] = alt.total_price
        result.panel_cost_by_preference[pref] = panel_cost(result)
        easy = result
        for other in ("cheapest", "easy_transport"):
            if other != pref:
                alt = calculate(spec.model_copy(update={"panel_preference": other}), compare_panels=False)
                result.panel_cost_by_preference[other] = panel_cost(alt)
                if other == "easy_transport":
                    easy = alt
        limit = rules["easy_transport_max_m"]
        result.easy_transport_needs_long_panels = any(p.stock_length_m > limit + EPS for p in easy.panel_plan)
    return result
