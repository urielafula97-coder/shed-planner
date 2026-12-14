"""Loads the fixed knowledge files: the catalog and the installation rules."""

import json
from functools import lru_cache
from pathlib import Path

KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "knowledge"


@lru_cache
def load_catalog() -> dict[str, dict]:
    """Return the catalog as {item_id: item}."""
    data = json.loads((KNOWLEDGE_DIR / "catalog.json").read_text(encoding="utf-8"))
    return {item["id"]: item for item in data["items"]}


@lru_cache
def load_rules() -> dict:
    """Return the installation rules."""
    return json.loads((KNOWLEDGE_DIR / "rules.json").read_text(encoding="utf-8"))


def get_item(item_id: str) -> dict:
    """Return one catalog item. Raises KeyError if it does not exist."""
    return load_catalog()[item_id]


def price_source() -> str:
    data = json.loads((KNOWLEDGE_DIR / "catalog.json").read_text(encoding="utf-8"))
    return data.get("_price_source", "unknown")
