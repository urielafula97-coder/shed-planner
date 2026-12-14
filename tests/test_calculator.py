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


def test_wall_panels_cutting_plan(scenario_1):
    result = calculator.calculate(scenario_1)
    walls = [p for p in result.panel_plan if p.use == "קירות"]
    # pieces: 3 front x 2.1, 3 back x 1.9, 4 sides x 2.1 = 20.4 m of 1 m-wide strips
    cuts = sorted(c for p in walls for c in p.cuts_m * p.count)
    assert cuts == sorted([2.1] * 7 + [1.9] * 3)
    # cheapest: five 5 m panels (25 m) instead of ten 2.7 m panels (27 m)
    assert {p.stock_length_m for p in walls} == {5.0}
    assert sum(p.count for p in walls) == 5
    line = next(l for l in result.lines if l.item_id == "wall_panel_5@5")
    assert line.unit_price == 5 * 65 and line.quantity == 5
    assert all(p.offcut_m >= 0 for p in walls)
    # minimum 1 spare, the shortest length that fits the longest piece (2.1 m -> 2.7 m)
    spare = next(l for l in result.lines if l.item_id == "wall_panel_5@2.7")
    assert spare.net_quantity == 0 and spare.quantity == 1


def test_roof(scenario_1):
    result = calculator.calculate(scenario_1)
    roof = [p for p in result.panel_plan if p.use == "גג"]
    # 3 + 2 x 0.1 overhang = 3.2 m -> 4 strips of hypot(2, 0.2) + 0.3 = 2.31 -> 2.35 m
    assert sorted(c for p in roof for c in p.cuts_m * p.count) == [2.35] * 4
    assert roof[0].stock_length_m == 5.0 and roof[0].count == 2   # two strips per 5 m panel
    assert qty(result, "roof_panel_5@5") == 2
    assert qty(result, "roof_panel_5@2.7") == 1                 # spare
    assert not any(line.item_id == "purlin_40x40" for line in result.lines)  # 2 m <= max span


def test_cutting_planner_prefers_short_panels_when_cheaper():
    plan = calculator.plan_panel_cuts([2.5] * 3, [2.7, 3.0, 5.0], 0.005)
    assert [stock for stock, _ in plan] == [2.7, 2.7, 2.7]     # 8.1 m beats 5 + 5 = 10 m


def test_easy_transport_uses_short_panels(scenario_1):
    easy = scenario_1.model_copy(update={"panel_preference": "easy_transport"})
    result = calculator.calculate(easy)
    assert {p.stock_length_m for p in result.panel_plan} <= {2.7, 3.0}
    costs = result.panel_cost_by_preference
    assert costs["cheapest"] < costs["easy_transport"]


def test_easy_transport_still_needs_5m_for_long_roof():
    spec = ShedSpec(width_m=3, depth_m=3, height_m=2.5, door="double", panel_preference="easy_transport")
    result = calculator.calculate(spec)
    roof = [p for p in result.panel_plan if p.use == "גג"]
    assert roof[0].stock_length_m == 5.0                       # 3.35 m roof strips
    assert result.easy_transport_needs_long_panels


def test_long_panel_flag_looks_at_the_easy_plan(scenario_1):
    # edge case 8: the cheapest plan uses 5 m panels, but easy transport needs none
    assert not calculator.calculate(scenario_1).easy_transport_needs_long_panels


def test_spare_panel_rounding():
    # 4x4 shed: walls 14 panels x 5% = 0.7 -> 1 spare 2.7 m (fits the 2.6 m pieces);
    # roof 5 panels x 5% = 0.25 -> 0, raised to the minimum of 1, 5 m (roof strips are 4.35 m)
    spec = ShedSpec(width_m=4, depth_m=4, height_m=2.6, roof_slope_percent=5, panel_thickness_cm="10")
    spare = {p.use: (p.count, p.stock_length_m)
             for p in calculator.calculate(spec).panel_plan if p.use.startswith("רזרבה")}
    assert spare == {"רזרבה לקירות (למקרה של טעות בחיתוך)": (1, 2.7),
                     "רזרבה לגג (למקרה של טעות בחיתוך)": (1, 5.0)}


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


def test_experienced_user_gets_a_smaller_margin_but_keeps_a_spare_panel():
    base = dict(width_m=3, depth_m=2, height_m=2.1, door="single", windows=[])
    beginner = calculator.calculate(ShedSpec(**base, experience="beginner"))
    expert = calculator.calculate(ShedSpec(**base, experience="experienced"))
    buy = {l.item_id: l.quantity for l in beginner.lines}
    for line in expert.lines:
        assert line.quantity <= buy.get(line.item_id, line.quantity)
    spares = [p for p in expert.panel_plan if not p.cuts_m]
    assert spares and all(p.count >= 1 for p in spares)
    assert set(expert.cost_by_experience) == {"beginner", "experienced"}
    assert expert.cost_by_experience["experienced"] <= expert.cost_by_experience["beginner"]


def test_prompt_shows_the_waste_numbers_from_rules():
    from shed_planner.assistant import SYSTEM_PROMPT
    from shed_planner.catalog import load_rules
    for level in load_rules()["waste_percent_by_experience"].values():
        assert f"פאנלים {level['panels']:g}%" in SYSTEM_PROMPT
