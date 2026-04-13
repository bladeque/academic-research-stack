from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from tools.providers.models import ResolvedWork
from tools.providers.protocols import FulltextSource, MetadataResolver


class CallbackMetadataResolver:
    """Bridge MCP or other runtimes: pass callables that call external tools."""

    def __init__(
        self,
        name: str,
        on_doi: Callable[[str], ResolvedWork | None] | None = None,
        on_title: Callable[[str], ResolvedWork | None] | None = None,
    ) -> None:
        self.name = name
        self._on_doi = on_doi
        self._on_title = on_title

    def resolve_by_doi(self, doi: str) -> ResolvedWork | None:
        if self._on_doi:
            return self._on_doi(doi)
        return None

    def resolve_by_title(self, title: str) -> ResolvedWork | None:
        if self._on_title:
            return self._on_title(title)
        return None


class CallbackFulltextSource:
    def __init__(
        self,
        name: str,
        on_fetch: Callable[[str, Path], dict[str, Any]],
    ) -> None:
        self.name = name
        self._on_fetch = on_fetch

    def fetch(self, url_or_doi: str, destination_path: str | Path) -> dict[str, Any]:
        return self._on_fetch(url_or_doi, Path(destination_path))
