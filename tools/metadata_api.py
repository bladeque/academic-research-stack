from __future__ import annotations

"""Public API for metadata resolution; implementations live in tools.providers."""

from tools.providers.http_metadata import CrossrefHTTPMetadata, OpenAlexHTTPMetadata
from tools.providers.models import ResolvedWork
from tools.providers.factory import get_metadata_resolver


def fetch_crossref_by_doi(doi: str) -> ResolvedWork | None:
    return CrossrefHTTPMetadata().resolve_by_doi(doi)


def fetch_openalex_by_doi(doi: str) -> ResolvedWork | None:
    return OpenAlexHTTPMetadata().resolve_by_doi(doi)


def search_openalex_title(title: str, per_page: int = 5) -> list[ResolvedWork]:
    return OpenAlexHTTPMetadata().search_by_title_many(title, per_page=per_page)


def resolve_work(
    doi: str | None = None, title: str | None = None, prefer: str = "openalex"
) -> ResolvedWork | None:
    resolver = get_metadata_resolver(prefer=prefer)
    if doi:
        return resolver.resolve_by_doi(doi)
    if title:
        return resolver.resolve_by_title(title)
    return None


__all__ = [
    "ResolvedWork",
    "resolve_work",
    "fetch_crossref_by_doi",
    "fetch_openalex_by_doi",
    "search_openalex_title",
]
