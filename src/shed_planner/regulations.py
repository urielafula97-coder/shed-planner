"""Ordinary code: checks the permit-exemption limits for a garden shed in Israel.

Source: Planning and Building Regulations (Works and Structures Exempt from a
Permit), 2014. See the "פטור מהיתר בנייה" section of knowledge/guide_he.md.
"""

from .models import ShedSpec

MAX_EXEMPT_AREA_M2 = 6.0
MAX_EXEMPT_HEIGHT_FLAT_M = 2.05
MAX_EXEMPT_HEIGHT_SLOPED_M = 2.40
OSB_FLOOR_BUILDUP_M = 0.118  # 10 cm joist + 18 mm OSB


def total_height_m(spec: ShedSpec) -> float:
    """Height from the ground to the top of the roof at the front wall."""
    floor = OSB_FLOOR_BUILDUP_M if spec.floor == "osb_on_joists" else 0.0
    roof = float(spec.panel_thickness_cm) / 100
    return round(spec.height_m + roof + floor, 3)


def check(spec: ShedSpec) -> list[str]:
    """Return human-readable warnings (Hebrew). An empty list never happens:
    the reporting duty always applies."""
    warnings: list[str] = []
    area = round(spec.width_m * spec.depth_m, 2)
    height = total_height_m(spec)

    if area > MAX_EXEMPT_AREA_M2:
        warnings.append(
            f"שטח המחסן {area} מ\"ר, יותר מ-{MAX_EXEMPT_AREA_M2:g} מ\"ר: "
            "נדרש היתר בנייה. כדי להישאר בפטור, הקטינו את המידות."
        )
    if height > MAX_EXEMPT_HEIGHT_SLOPED_M:
        warnings.append(
            f"הגובה הכולל כ-{height} מ' (כולל רצפה וגג), יותר מ-{MAX_EXEMPT_HEIGHT_SLOPED_M} מ': "
            "נדרש היתר בנייה."
        )
    elif height > MAX_EXEMPT_HEIGHT_FLAT_M:
        warnings.append(
            f"הגובה הכולל כ-{height} מ' (כולל רצפה וגג). הפטור מתיר עד {MAX_EXEMPT_HEIGHT_FLAT_M} מ', "
            f"ועד {MAX_EXEMPT_HEIGHT_SLOPED_M} מ' בגג משופע. הגג כאן משופע, אבל כדאי לוודא מול הוועדה המקומית."
        )
    if area <= MAX_EXEMPT_AREA_M2 and height <= MAX_EXEMPT_HEIGHT_SLOPED_M:
        warnings.append(
            "המידות בגבולות הפטור מהיתר (מחסן מחומרים קלים, מחסן אחד ליחידת דיור). "
            "יש לדווח לרשות המקומית על העבודה ולבדוק את התב\"ע וההנחיות המרחביות."
        )
    return warnings
