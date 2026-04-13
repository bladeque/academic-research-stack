"""Pluggable metadata and fulltext providers (HTTP defaults, MCP bridges via callbacks)."""

from tools.providers.callbacks import CallbackFulltextSource, CallbackMetadataResolver
from tools.providers.factory import (
    get_fulltext_source,
    get_metadata_resolver,
    set_fulltext_source,
    set_metadata_resolver,
)
from tools.providers.models import ResolvedWork
from tools.providers.protocols import FulltextSource, LibrarySink, MetadataResolver

__all__ = [
    "CallbackFulltextSource",
    "CallbackMetadataResolver",
    "FulltextSource",
    "LibrarySink",
    "MetadataResolver",
    "ResolvedWork",
    "get_fulltext_source",
    "get_metadata_resolver",
    "set_fulltext_source",
    "set_metadata_resolver",
]
