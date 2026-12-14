"""Ordinary code (not AI): validates a ShedSpec and computes the shopping list.

Every number in the shopping list comes from here, from the fixed catalog and
the fixed rules. The LLM never computes quantities.
"""

import math

from . import regulations
from .catalog import get_item, load_rules, price_source
from .models import (
    STAGE_ORDER,
    PanelPiece,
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


def packs(count: float, pack_size: int, waste: float) -> int:
    """Number of packs for `count` units plus a waste margin."""
    return math.ceil(count * (1 + waste) / pack_size - EPS)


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

    if back_height(spec) < 1.6 - EPS:
        errors.append(
            f"הקיר האחורי יוצא נמוך מדי ({back_height(spec):.2f} מ'). "
            "הגדילו את הגובה או הקטינו את שיפוע הגג."
        )
    return errors


# ------------------------------------------------------------ calculation


def calculate(spec: ShedSpec) -> ShoppingList:
    """Compute the shopping list. Raises SpecError if the spec is invalid."""
    errors = validate(spec)
    if errors:
        raise SpecError(errors)

    rules = load_rules()
    waste = rules["waste_factor"]
    kerf = rules["saw_kerf_m"]
    cover = rules["panel_cover_width_m"]
    step = rules["panel_length_round_up_m"]
    thickness = spec.panel_thickness_cm
    t_m = float(thickness) / 100

    W, D, H = spec.width_m, spec.depth_m, spec.height_m
    H_back = back_height(spec)
    rise = H - H_back

    lines: list[ShoppingLine] = []

    def add(item_id: str, quantity: float, note: str = "") -> None:
        if quantity <= 0:
            return
        item = get_item(item_id)
        unit_price = item["price"]
        lines.append(
            ShoppingLine(
                stage=item["stage"],
                item_id=item_id,
                name=item["name"],
                quantity=round(quantity, 2),
                unit=item["unit"],
                unit_price=unit_price,
                total_price=round(quantity * unit_price, 2),
                note=note,
            )
        )

    # ---- Stage 1: floor
    if spec.floor == "osb_on_joists":
        joist_bar = get_item("joist_5x10")["bar_length_m"]
        joist_count = math.floor(W / rules["floor_joist_spacing_m"] + EPS) + 1
        # 2 rim joists along the width; inner joists fit between them (minus 2 x 5 cm)
        joist_pieces = [D - 0.1] * joist_count + [W] * 2
        joists = bars_needed(split_long(joist_pieces, joist_bar, 0.0), joist_bar, kerf)
        add("joist_5x10", joists, f"{joist_count} קורות לאורך העומק כל 50 ס\"מ + 2 קורות היקף")

        osb = get_item("osb_18")
        sheets = math.ceil(W * D * (1 + waste) / osb["sheet_area_m2"] - EPS)
        add("osb_18", sheets, f"שטח רצפה {W * D:.2f} מ\"ר + 10% פחת")
        add("wood_screw", packs(sheets * rules["wood_screws_per_osb_sheet"], 100, waste))
        pads_per_joist = math.ceil(D / rules["leveling_pad_spacing_m"] - EPS) + 1
        add("leveling_pad", joist_count * pads_per_joist, "רפידה כל 60 ס\"מ מתחת לכל קורה")

    # ---- Stage 2: walls
    side_len = D - 2 * t_m  # side walls sit between front and back walls
    front_n = math.ceil(W / cover - EPS)
    back_n = math.ceil(W / cover - EPS)
    side_n = math.ceil(side_len / cover - EPS)
    pieces = [
        PanelPiece(use="קיר קדמי", count=front_n, length_m=ceil_to(H, step)),
        PanelPiece(use="קיר אחורי", count=back_n, length_m=ceil_to(H_back, step)),
        PanelPiece(use="קירות צד (נחתכים באלכסון)", count=2 * side_n, length_m=ceil_to(H, step)),
    ]
    wall_area = sum(p.count * cover * p.length_m for p in pieces)
    add(f"wall_panel_{thickness}", wall_area,
        f"{sum(p.count for p in pieces)} פאנלים; פתחי דלת וחלון נחתכים מהפאנלים")

    door = get_item("door_double" if spec.door == "double" else "door_single")
    window_items = [get_item(f"window_{w.size}") for w in spec.windows]
    perimeter_pieces = [W, W, side_len, side_len]
    u_pieces = perimeter_pieces * 2  # bottom track + top track
    u_pieces += [door["height_m"], door["height_m"], door["width_m"]]
    for w in window_items:
        u_pieces += [w["width_m"], w["width_m"], w["height_m"], w["height_m"]]
    u_bar = get_item(f"u_profile_{thickness}")["bar_length_m"]
    add(f"u_profile_{thickness}", bars_needed(u_pieces, u_bar, kerf),
        "מסילה תחתונה ועליונה בהיקף + מסגרת לפתחים")

    corner_bar = get_item("corner_flashing")["bar_length_m"]
    corner_pieces = split_long([H] * 4, corner_bar, rules["flashing_overlap_m"])
    add("corner_flashing", bars_needed(corner_pieces, corner_bar, kerf), "4 פינות")

    wall_panels = sum(p.count for p in pieces)
    add("panel_screw", packs(wall_panels * rules["wall_screws_per_panel"], 100, waste))
    perimeter = 2 * (W + D)
    add("anchor", packs(perimeter / rules["anchor_spacing_m"], 100, waste),
        "קיבוע המסילה התחתונה לרצפה כל 50 ס\"מ")

    # ---- Stage 3: roof
    roof_width = W + 2 * rules["roof_overhang_side_m"]
    roof_len = ceil_to(
        math.hypot(D, rise) + rules["roof_overhang_front_m"] + rules["roof_overhang_back_m"], step
    )
    roof_n = math.ceil(roof_width / cover - EPS)
    pieces.append(PanelPiece(use="גג", count=roof_n, length_m=roof_len))
    add(f"roof_panel_{thickness}", roof_n * cover * roof_len, f"{roof_n} פאנלים באורך {roof_len:g} מ'")

    max_span = rules["max_roof_span_m"][thickness]
    purlins = max(0, math.ceil(D / max_span - EPS) - 1)
    if purlins:
        purlin_bar = get_item("purlin_40x40")["bar_length_m"]
        add("purlin_40x40", bars_needed([W] * purlins, purlin_bar, kerf),
            f"{purlins} מרישות: העומק גדול מהמפתח המותר ({max_span:g} מ') לפאנל {thickness} ס\"מ")
    supports = 2 + purlins
    add("roof_screw", packs(roof_n * supports * rules["roof_screws_per_panel_per_support"], 100, waste),
        f"3 ברגים לכל פאנל בכל אחת מ-{supports} נקודות התמיכה")

    flash_bar = get_item("roof_flashing")["bar_length_m"]
    flash_pieces = split_long([roof_width, roof_width, roof_len, roof_len], flash_bar,
                              rules["flashing_overlap_m"])
    add("roof_flashing", bars_needed(flash_pieces, flash_bar, kerf), "היקף הגג")

    # ---- Stage 4: openings
    add(door["id"], 1)
    for size in ("small", "large"):
        count = sum(1 for w in spec.windows if w.size == size)
        add(f"window_{size}", count)

    # ---- Stage 5: sealing
    flashing_length = 4 * H + 2 * roof_width + 2 * roof_len
    add("stitch_screw", packs(flashing_length / rules["stitch_screw_spacing_m"], 100, waste),
        "בורג כל 45 ס\"מ לאורך הפלשונגים")
    joints = (
        4 * H  # corners
        + 2 * perimeter  # wall-floor and wall-roof joints
        + 2 * door["height_m"] + door["width_m"]
        + sum(2 * (w["width_m"] + w["height_m"]) for w in window_items)
    )
    add("sealant", math.ceil(joints * (1 + waste) / get_item("sealant")["coverage_m"] - EPS),
        f"כ-{joints:.1f} מ' של חיבורים לאיטום")
    if roof_n > 1:
        overlaps = (roof_n - 1) * roof_len
        add("butyl_tape", math.ceil(overlaps * (1 + waste) / get_item("butyl_tape")["coverage_m"] - EPS),
            "חפיפות בין פאנלי הגג")
    add("foam_filler", math.ceil(2 * roof_width * (1 + waste) / get_item("foam_filler")["coverage_m"] - EPS),
        "קצה קדמי ואחורי של הגג")

    # ---- totals
    lines.sort(key=lambda line: STAGE_ORDER.index(line.stage))
    stage_totals: dict[str, float] = {}
    for line in lines:
        stage_totals[line.stage] = round(stage_totals.get(line.stage, 0) + line.total_price, 2)

    note = (
        "המחירים הם הערכה בלבד (מקור: knowledge/catalog.json). "
        "בקשו הצעת מחיר מספק ועדכנו את הקטלוג."
        if price_source() == "estimate"
        else "המחירים לפי הקטלוג."
    )
    return ShoppingList(
        spec=spec,
        lines=lines,
        stage_totals=stage_totals,
        total_price=round(sum(stage_totals.values()), 2),
        warnings=regulations.check(spec),
        panel_pieces=pieces,
        price_note=note,
    )
