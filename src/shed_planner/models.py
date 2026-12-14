"""Shared types used by all modules. No logic lives here."""

from typing import Literal

from pydantic import BaseModel, Field

PanelThickness = Literal["5", "10"]
Stage = Literal["safety", "floor", "walls", "roof", "openings", "sealing"]

STAGE_ORDER: list[Stage] = ["safety", "floor", "walls", "roof", "openings", "sealing"]
STAGE_NAMES_HE: dict[str, str] = {
    "safety": "לפני שמתחילים: ציוד בטיחות",
    "floor": "שלב 1: רצפה",
    "walls": "שלב 2: קירות",
    "roof": "שלב 3: גג",
    "openings": "שלב 4: דלת וחלונות",
    "sealing": "שלב 5: איטום וגימור",
}


class Window(BaseModel):
    """One window. The size is chosen from the catalog."""

    size: Literal["small", "large"] = Field(
        description="small = 60x60 cm, large = 100x60 cm"
    )
    wall: Literal["front", "back", "left", "right"] = Field(
        default="left", description="Which wall the window is in"
    )


class ShedSpec(BaseModel):
    """Complete specification of a mono-pitch insulated-panel shed.

    Width is the front wall (the wall with the door). Depth is the side walls.
    Height is the height of the front (higher) wall; the roof slopes to the back.
    """

    width_m: float = Field(description="Front wall length in meters (the door wall)")
    depth_m: float = Field(description="Side wall length in meters")
    height_m: float = Field(description="Front wall height in meters")
    roof_slope_percent: float = Field(
        default=10, description="Roof slope toward the back, in percent (5-20)"
    )
    panel_thickness_cm: PanelThickness = Field(
        default="5", description="Panel thickness in cm: 5 or 10"
    )
    door: Literal["single", "double"] = Field(
        default="single", description="single = 90x200 cm, double = 160x200 cm"
    )
    windows: list[Window] = Field(default_factory=list)
    floor: Literal["osb_on_joists", "existing_slab"] = Field(
        default="osb_on_joists",
        description=(
            "osb_on_joists = wooden floor (joists + OSB boards); "
            "existing_slab = the shed stands on an existing concrete slab, no floor"
        ),
    )
    panel_preference: Literal["cheapest", "easy_transport"] = Field(
        default="cheapest",
        description=(
            "cheapest = buy the panel lengths with the lowest total cost (often 5 m panels); "
            "easy_transport = only 2.7 m and 3 m panels where possible, easier to carry, may cost more"
        ),
    )
    include_safety_gear: bool = Field(
        default=True, description="Add safety gear (gloves, glasses, ear protection) to the list"
    )
    experience: Literal["beginner", "experienced"] = Field(
        default="beginner",
        description=(
            "beginner = first build, larger waste margin; "
            "experienced = has built with panels before, smaller waste margin (still at least 1 spare panel)"
        ),
    )


class ShoppingLine(BaseModel):
    """One line of the shopping list.

    net_quantity is what the shed needs exactly; quantity is what to buy:
    net plus the waste margin of the item's group, rounded up to sale units.
    Both are in the item's sale unit.
    """

    stage: Stage
    item_id: str
    name: str
    net_quantity: float
    quantity: float
    unit: str
    waste_percent: float
    unit_price: float
    total_price: float
    note: str = ""
    check_on_purchase: str = ""


class PanelCut(BaseModel):
    """Cutting plan for panels: `count` stock panels of `stock_length_m`,
    each cut into the pieces `cuts_m`, leaving `offcut_m`. A spare panel has
    no cuts."""

    use: str
    stock_length_m: float
    count: int
    cuts_m: list[float]
    offcut_m: float


class ShoppingList(BaseModel):
    """The calculator's result."""

    spec: ShedSpec
    lines: list[ShoppingLine]
    stage_totals: dict[str, float]
    total_price: float
    warnings: list[str]
    panel_plan: list[PanelCut]
    easy_transport_needs_long_panels: bool = Field(
        default=False, description="True if even easy_transport needs panels longer than 3 m"
    )
    panel_cost_by_preference: dict[str, float] = Field(
        default_factory=dict, description="Panel cost under each panel_preference, to compare"
    )
    cost_by_experience: dict[str, float] = Field(
        default_factory=dict, description="Total price under each experience level, to compare"
    )
    price_note: str
