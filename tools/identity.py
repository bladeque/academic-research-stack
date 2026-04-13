from __future__ import annotations

import re
import unicodedata
from typing import Final

from rapidfuzz import fuzz

_TITLE_NOISE: Final[re.Pattern[str]] = re.compile(
    r"[\s\W]+", flags=re.UNICODE
)


def normalize_title(title: str) -> str:
    if not title:
        return ""
    t = unicodedata.normalize("NFKD", title)
    t = t.lower().strip()
    t = _TITLE_NOISE.sub(" ", t)
    return t.strip()


def first_author_key(authors: str | None) -> str:
    if not authors:
        return ""
    first = authors.split(",")[0].split(" and ")[0].strip().lower()
    return re.sub(r"[^\w\s]", "", first, flags=re.UNICODE).split()[0] if first else ""


def title_year_fuzzy_match(
    title_a: str, title_b: str, year_a: int | None, year_b: int | None, cutoff: int = 92
) -> bool:
    if year_a is not None and year_b is not None and abs(year_a - year_b) > 2:
        return False
    na = normalize_title(title_a)
    nb = normalize_title(title_b)
    if not na or not nb:
        return False
    return bool(fuzz.ratio(na, nb) >= cutoff)
