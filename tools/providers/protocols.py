from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from tools.providers.models import ResolvedWork


@runtime_checkable
class MetadataResolver(Protocol):
    """Pluggable scholarly metadata: HTTP APIs, MCP bridges, or stubs."""

    name: str

    def resolve_by_doi(self, doi: str) -> ResolvedWork | None: ...

    def resolve_by_title(self, title: str) -> ResolvedWork | None: ...


@runtime_checkable
class FulltextSource(Protocol):
    """Pluggable PDF or full-text acquisition (Unpaywall, Anna's, MCP download, etc.)."""

    name: str

    def fetch(self, url_or_doi: str, destination_path: str | Path) -> dict[str, Any]: ...


class LibrarySink(Protocol):
    """Optional export to a reference manager (e.g. Zotero MCP); not wired by default."""

    name: str

    def push_item(self, work: ResolvedWork, pdf_path: Path | None = None) -> dict[str, Any]: ...
