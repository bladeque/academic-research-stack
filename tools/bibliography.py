from __future__ import annotations

import logging
import re
from typing import Any

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

_REF_HEADINGS: tuple[str, ...] = (
    "references",
    "reference",
    "bibliography",
    "works cited",
    "literature cited",
)

_DOI_PATTERN: re.Pattern[str] = re.compile(
    r"(?:doi:\s*|https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[^\s\]]+)",
    re.IGNORECASE,
)

_ARXIV_PATTERN: re.Pattern[str] = re.compile(
    r"arxiv[:\s]*(\d{4}\.\d{4,5}(?:v\d+)?)", re.IGNORECASE
)


def _find_references_start_page(doc: fitz.Document) -> int | None:
    search_pages = list(range(max(0, len(doc) - 40), len(doc)))
    for pn in reversed(search_pages):
        page = doc[pn]
        text = page.get_text("text") or ""
        low = text.lower()
        for h in _REF_HEADINGS:
            idx = low.find(h)
            if idx != -1 and (idx < 80 or "\n" in text[max(0, idx - 40) : idx + 40]):
                return pn
    return None


def _lines_from_page_onward(doc: fitz.Document, start_page: int) -> list[str]:
    lines: list[str] = []
    for pn in range(start_page, len(doc)):
        t = doc[pn].get_text("text") or ""
        for raw in t.splitlines():
            s = raw.strip()
            if s:
                lines.append(s)
    return lines


def _trim_after_acknowledgments(lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        low = line.lower()
        if low.startswith("acknowledgment") or low.startswith("acknowledgement"):
            break
        out.append(line)
    return out


def extract_reference_section_text(pdf_path: str, max_chars: int = 120_000) -> str:
    doc = fitz.open(pdf_path)
    try:
        sp = _find_references_start_page(doc)
        if sp is None:
            text = ""
            for pn in range(max(0, len(doc) - 15), len(doc)):
                text += doc[pn].get_text("text") or ""
            lines = [s.strip() for s in text.splitlines() if s.strip()]
        else:
            lines = _lines_from_page_onward(doc, sp)
        lines = _trim_after_acknowledgments(lines)
        blob = "\n".join(lines)
        return blob[:max_chars]
    finally:
        doc.close()


def parse_reference_entries(blob: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    current: list[str] = []
    year_boundary = re.compile(r"^\s*\[\d+\]\s+|^\s*\d{4}\.\s+|^[A-Z][a-z]+,\s+[A-Z]")

    for line in blob.splitlines():
        line = line.strip()
        if not line:
            continue
        if current and (year_boundary.match(line) or line.startswith("[")):
            entries.append(_entry_from_block(current))
            current = [line]
        else:
            current.append(line)
    if current:
        entries.append(_entry_from_block(current))
    return [e for e in entries if e.get("raw_text")]


def _entry_from_block(lines: list[str]) -> dict[str, Any]:
    raw = " ".join(lines).strip()
    dois = _DOI_PATTERN.findall(raw)
    arxivs = _ARXIV_PATTERN.findall(raw)
    doi = dois[0].rstrip(").,;") if dois else None
    arxiv = arxivs[0] if arxivs else None
    title_guess = raw
    if doi:
        title_guess = raw.split(doi)[0].strip(" .;,-")
    return {
        "raw_text": raw[:2000],
        "doi": doi,
        "arxiv_id": arxiv,
        "title_hint": title_guess[:500] if not doi else None,
    }


def extract_structured_references(pdf_path: str) -> list[dict[str, Any]]:
    blob = extract_reference_section_text(pdf_path)
    if not blob.strip():
        return []
    return parse_reference_entries(blob)
