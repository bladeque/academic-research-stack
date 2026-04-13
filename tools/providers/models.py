from __future__ import annotations

from pydantic import BaseModel


class ResolvedWork(BaseModel):
    """Scholarly work metadata aligned across providers (OpenAlex, Crossref, MCP bridges, etc.)."""

    title: str
    authors_display: str = ""
    year: int | None = None
    doi: str | None = None
    openalex_id: str | None = None
    abstract: str | None = None
    venue_hint: str | None = None
