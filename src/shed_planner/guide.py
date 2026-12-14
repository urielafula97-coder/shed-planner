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


def _variants(word: str) -> set[str]:
    """A word and its forms without one Hebrew prefix (ו, ה, ב, ל...) and
    without a plural suffix (ים, ות), so "ברוחות" also matches "רוח"."""
    forms = {word}
    if len(word) >= 3 and word[0] in HEBREW_PREFIXES:
        forms.add(word[1:])
    for form in list(forms):
        if len(form) > 3 and form[-2:] in ("ים", "ות"):
            forms.add(form[:-2])
    return {f for f in forms if len(f) >= 2}


def _words(text: str) -> list[str]:
    words = [w.strip("\"'׳") for w in re.findall(r"[\w\"׳']+", text.lower())]
    return [w for w in words if len(w) >= 2]


def _terms(text: str) -> set[str]:
    terms: set[str] = set()
    for word in _words(text):
        if word not in STOP_WORDS:
            terms |= _variants(word)
    return terms


def _counts(text: str) -> dict[str, int]:
    """How many words of the text have each form. Whole words only, so
    "רוח" (wind) does not match inside "רוחב" (width)."""
    counts: dict[str, int] = {}
    for word in _words(text):
        for form in _variants(word):
            counts[form] = counts.get(form, 0) + 1
    return counts


def search(query: str, k: int = 3) -> list[GuideSection]:
    """Return up to k sections that best match the query, best first."""
    terms = _terms(query)
    sections = load_sections()
    title_counts = [_counts(s.title) for s in sections]
    body_counts = [_counts(s.text) for s in sections]
    # rare words matter more than words that appear in every section (IDF)
    idf = {
        t: math.log((len(sections) + 1) / (1 + sum(
            1 for tc, bc in zip(title_counts, body_counts) if t in tc or t in bc)))
        for t in terms
    }
    scored: list[tuple[float, int, GuideSection]] = []
    for index, section in enumerate(sections):
        score = sum(idf[t] * (3 * title_counts[index].get(t, 0) + min(body_counts[index].get(t, 0), 3))
                    for t in terms)
        if score > 0:
            scored.append((score, -index, section))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [section for _, _, section in scored[:k]]


def section_titles() -> list[str]:
    """Titles of all sections, so the LLM can choose good search words."""
    return [section.title for section in load_sections()]
