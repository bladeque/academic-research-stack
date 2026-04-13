import logging
import os
import re
from typing import Any

import fitz  # PyMuPDF

from tools.bibliography import extract_structured_references
from tools.registry import registry, tool_error, tool_result

logger = logging.getLogger(__name__)


def extract_citations_from_pdf(pdf_path: str) -> list[dict[str, Any]]:
    """
    Extracts potential citations and their surrounding context from a PDF.
    Uses heuristic patterns: [number] or (Author, Year).
    """
    try:
        doc = fitz.open(pdf_path)
        all_citations = []

        # Heuristic patterns for citations
        bracket_pattern = re.compile(r'\[(\d+(?:,\s*\d+|-\d+)*)\]')
        paren_pattern = re.compile(r'\(([A-Z][a-zA-Z\s]+(?: et al\.)?,\s*\d{4})\)')

        for page_num, page in enumerate(doc):
            text = page.get_text("text")

            for match in bracket_pattern.finditer(text):
                start, end = match.span()
                context = text[max(0, start - 150):min(len(text), end + 150)].replace('\n', ' ').strip()
                all_citations.append({
                    "citation": match.group(0),
                    "context": context,
                    "page": page_num + 1,
                    "type": "numeric"
                })

            for match in paren_pattern.finditer(text):
                start, end = match.span()
                context = text[max(0, start - 150):min(len(text), end + 150)].replace('\n', ' ').strip()
                all_citations.append({
                    "citation": match.group(0),
                    "context": context,
                    "page": page_num + 1,
                    "type": "author-year"
                })

        doc.close()
        return all_citations
    except Exception:
        logger.exception("Error analyzing PDF %s", pdf_path)
        raise


def classify_citation_intent(context_snippet: str) -> str:
    """Classify citation intent from local context (keyword heuristics)."""
    if not context_snippet:
        return "Foundational"

    # Heuristic keyword-based fallback (avoids needing a live LLM call per citation)
    context_lower = context_snippet.lower()
    contradiction_signals = ["however", "contrast", "disagree", "contradict", "challenge",
                              "disputes", "refute", "unlike", "oppose", "whereas"]
    support_signals = ["support", "confirm", "consistent", "align", "agree", "extend",
                       "corroborate", "similar", "accordance", "following"]

    for word in contradiction_signals:
        if word in context_lower:
            return "Contradictory"
    for word in support_signals:
        if word in context_lower:
            return "Supportive"
    return "Foundational"


def handle_analyze_pdf(args: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    pdf_path = args.get("file_path")
    mode = args.get("mode", "in_text")
    if not pdf_path:
        return tool_error("Missing 'file_path' argument")

    if not os.path.exists(pdf_path):
        return tool_error(f"File not found: {pdf_path}")

    try:
        if mode == "in_text":
            return tool_result(
                success=True, citations=extract_citations_from_pdf(pdf_path)
            )
        if mode == "references":
            return tool_result(
                success=True, structured_references=extract_structured_references(pdf_path)
            )
        return tool_result(
            success=True,
            citations=extract_citations_from_pdf(pdf_path),
            structured_references=extract_structured_references(pdf_path),
        )
    except Exception as e:
        return tool_error(str(e))


# Tool Registry
registry.register(
    name="analyze_pdf_citations",
    toolset="academic_engine",
    schema={
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "Absolute path to the PDF file to analyze"},
            "mode": {
                "type": "string",
                "enum": ["in_text", "references", "both"],
                "default": "in_text",
                "description": "in_text: heuristic markers; references: bibliography/DOI extraction; both",
            },
        },
        "required": ["file_path"],
        "description": "Extracts in-text citation markers and/or structured reference entries from a PDF.",
    },
    handler=handle_analyze_pdf,
    emoji="🔍"
)
