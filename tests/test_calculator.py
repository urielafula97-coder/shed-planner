"""Tests for the ordinary-code part. Expected values were checked by hand."""

import pytest

from shed_planner import calculator, regulations
from shed_planner.models import ShedSpec, Window


def qty(result, item_id):
    return next(line.quantity for line in result.lines if line.item_id == item_id)


@pytest.fixture
def scenario_1():
    # "shed 2 by 3 meters, 2.1 high, one door, one small window, wooden floor"
    return ShedSpec(width_m=3, depth_m=2, height_m=2.1, windows=[Window(size="small", wall="left")])


def test_wall_panels(scenario_1):
    result = calculator.calculate(scenario_1)
    pieces = {p.use: (p.count, p.length_m) for p in result.panel_pieces}
    assert pieces["קיר קדמי"] == (3, 2.1)          # 3 m wide / 1 m cover
    assert pieces["קיר אחורי"] == (3, 1.9)          # 2.1 - 2 m * 10%
    assert pieces["קירות צד (נחתכים באלכסון)"] == (4, 2.1)  # (2 - 0.1) / 1 -> 2 per side
    line = next(l for l in result.lines if l.item_id == "wall_panel_5")
    assert line.net_quantity == pytest.approx(3 * 2.1 + 3 * 1.9 + 4 * 2.1)
    # 10 panels x 5% = 0.5 -> 1 spare panel of the longest length (2.1 m)
    assert pieces["רזרבה לקירות (למקרה של טעות בחיתוך)"] == (1, 2.1)
    assert line.quantity == pytest.approx(line.net_quantity + 2.1)
    assert line.unit_price == 65


def test_roof(scenario_1):
    result = calculator.calculate(scenario_1)
    roof = next(p for p in result.panel_pieces if p.use == "גג")
    assert roof.count == 4                           # 3 + 2 x 0.1 overhang = 3.2 -> 4 panels
    assert roof.length_m == 2.35                     # hypot(2, 0.2) + 0.3 = 2.31 -> 2.35
    assert qty(result, "roof_panel_5") == pytest.approx(4 * 2.35)  # 4 x 5% = 0.2 -> no spare
    assert not any(line.item_id == "purlin_40x40" for line in result.lines)  # 2 m <= max span


def test_floor(scenario_1):
    result = calculator.calculate(scenario_1)
    assert qty(result, "osb_18") == 3                # 6 m2 / 2.98 = 2.02, + 10% = 2.22 -> 3
    assert qty(result, "joist_5x10") == 6            # 7 x 1.9 + 2 x 3 = 19.3 m, + 10% = 21.2 m -> 6 bars (FFD also 6)
    assert qty(result, "wood_screw") == 1            # 2.02 sheets x 30 = 61, + 15% = 70 -> 1 pack


def test_buy_is_never_less_than_net(scenario_1):
    for line in calculator.calculate(scenario_1).lines:
        assert line.quantity >= line.net_quantity


def test_safety_gear_optional(scenario_1):
    assert "safety" in calculator.calculate(scenario_1).stage_totals
    without = scenario_1.model_copy(update={"include_safety_gear": False})
    assert "safety" not in calculator.calculate(without).stage_totals


def test_stages_and_total(scenario_1):
    result = calculator.calculate(scenario_1)
    assert list(result.stage_totals) == ["safety", "floor", "walls", "roof", "openings", "sealing"]
    assert result.total_price == pytest.approx(sum(l.total_price for l in result.lines))


def test_no_floor_on_existing_slab():
    spec = ShedSpec(width_m=3, depth_m=3, height_m=2.5, door="double", floor="existing_slab")
    result = calculator.calculate(spec)
    assert "floor" not in result.stage_totals
    assert qty(result, "purlin_40x40") == 1          # 3 m depth > 2 m span -> 1 purlin


def test_door_needs_tall_enough_wall():
    errors = calculator.validate(ShedSpec(width_m=3, depth_m=2, height_m=2.0))
    assert any("2.05" in e for e in errors)
    with pytest.raises(calculator.SpecError):
        calculator.calculate(ShedSpec(width_m=3, depth_m=2, height_m=2.0))


def test_double_door_too_wide_for_small_shed():
    errors = calculator.validate(ShedSpec(width_m=1.5, depth_m=1.5, height_m=2.1, door="double"))
    assert any("לא נכנסת" in e for e in errors)


def test_out_of_range():
    assert calculator.validate(ShedSpec(width_m=6, depth_m=2, height_m=2.1))


def test_bars_first_fit():
    assert calculator.bars_needed([3, 3, 2, 2], 6, 0) == 2
    assert calculator.bars_needed([2.0, 2.0], 4, 0.005) == 2   # kerf matters
    assert calculator.split_long([3.2], 3.0, 0.1) == [3.0, 0.3]


def test_regulations():
    small = ShedSpec(width_m=2, depth_m=3, height_m=2.1)
    assert any("בגבולות הפטור" in w for w in regulations.check(small))
    big = ShedSpec(width_m=3, depth_m=3, height_m=2.5, floor="existing_slab")
    warnings = regulations.check(big)
    assert any("9.0" in w for w in warnings) and any("נדרש היתר" in w for w in warnings)
