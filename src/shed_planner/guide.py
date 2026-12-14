"""Ordinary code: keyword search over the fixed installation guide.

The guide is small (a few pages), so plain keyword retrieval is enough and is
fully deterministic. If the guide grows, this module is the single place to
replace with vector (RAG) retrieval: the interface stays the same.
"""

import math
import re
from dataclasses import dataclass
from functools import lru_cache

from .catalog import KNOWLEDGE_DIR

HEBREW_PREFIXES = "והבלמשכ"
STOP_WORDS = {"איך", "מה", "של", "את", "על", "אני", "צריך", "אפשר", "לא", "כן", "זה", "עם", "או", "גם", "כדי", "יש"}


@dataclass
class GuideSection:
    title: str
    text: str


@lru_cache
def load_sections() -> list[GuideSection]:
    """Split guide_he.md into sections by its '## ' headings."""
    raw = (KNOWLEDGE_DIR / "guide_he.md").read_text(encoding="utf-8")
    sections: list[GuideSection] = []
    for block in re.split(r"^## ", raw, flags=re.MULTILINE)[1:]:
        title, _, body = block.partition("\n")
        if title.strip() == "מקורות":  # bibliography, not content
            continue
        sections.append(GuideSection(title=title.strip(), text=body.strip()))
    return sections


def _terms(text: str) -> set[str]:
    words = re.findall(r"[\w\"׳']+", text.lower())
    terms: set[str] = set()
    for word in words:
        word = word.strip("\"'׳")
        if len(word) < 2 or word in STOP_WORDS:
            continue
        terms.add(word)
        # Hebrew attaches prefixes (ו, ה, ב, ל...) to words: also try without one
        if len(word) >= 3 and word[0] in HEBREW_PREFIXES:
            terms.add(word[1:])
        # ...and plural suffixes (ים, ות)
        if len(word) > 4 and word[-2:] in ("ים", "ות"):
            terms.add(word[:-2])
    return terms


def search(query: str, k: int = 3) -> list[GuideSection]:
    """Return up to k sections that best match the query, best first."""
    terms = _terms(query)
    sections = load_sections()
    # rare words matter more than words that appear in every section (IDF)
    idf = {
        t: math.log((len(sections) + 1) / (1 + sum(t in (s.title + s.text).lower() for s in sections)))
        for t in terms
    }
    scored: list[tuple[float, int, GuideSection]] = []
    for index, section in enumerate(sections):
        title, body = section.title.lower(), section.text.lower()
        score = sum(idf[t] * (3 * title.count(t) + min(body.count(t), 3)) for t in terms)
        if score > 0:
            scored.append((score, -index, section))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [section for _, _, section in scored[:k]]


def section_titles() -> list[str]:
    """Titles of all sections, so the LLM can choose good search words."""
    return [section.title for section in load_sections()]
