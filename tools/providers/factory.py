from __future__ import annotations

import os
from typing import Final

from tools.providers.http_fulltext import (
    ChainedFulltextSource,
    DirectHttpFulltext,
    UnpaywallDoiFulltext,
)
from tools.providers.http_metadata import (
    ChainedMetadataResolver,
    CrossrefHTTPMetadata,
    OpenAlexHTTPMetadata,
)
from tools.providers.protocols import FulltextSource, MetadataResolver

_ENV_META_CHAIN = "ACADEMIC_STACK_METADATA_CHAIN"
_ENV_FULLTEXT_CHAIN = "ACADEMIC_STACK_FULLTEXT_CHAIN"

_METADATA_OVERRIDE: MetadataResolver | None = None
_FULLTEXT_OVERRIDE: FulltextSource | None = None

_BUILTIN_META: Final[dict[str, MetadataResolver]] = {}


def _meta_registry() -> dict[str, MetadataResolver]:
    if not _BUILTIN_META:
        _BUILTIN_META["openalex"] = OpenAlexHTTPMetadata()
        _BUILTIN_META["crossref"] = CrossrefHTTPMetadata()
    return _BUILTIN_META


def set_metadata_resolver(resolver: MetadataResolver | None) -> None:
    """Host-injected resolver (e.g. MCP-only chain). Pass None to restore defaults."""
    global _METADATA_OVERRIDE
    _METADATA_OVERRIDE = resolver


def set_fulltext_source(source: FulltextSource | None) -> None:
    """Host-injected fulltext pipeline (e.g. Anna's Archive MCP). Pass None to restore defaults."""
    global _FULLTEXT_OVERRIDE
    _FULLTEXT_OVERRIDE = source


def get_metadata_resolver(prefer: str = "openalex") -> MetadataResolver:
    if _METADATA_OVERRIDE is not None:
        return _METADATA_OVERRIDE
    reg = _meta_registry()
    raw = os.environ.get(_ENV_META_CHAIN)
    if raw:
        keys = [k.strip().lower() for k in raw.split(",") if k.strip()]
        chain = [reg[k] for k in keys if k in reg]
        if chain:
            return ChainedMetadataResolver(chain, name="env_metadata_chain")
    oa = reg["openalex"]
    cr = reg["crossref"]
    if prefer == "openalex":
        return ChainedMetadataResolver([oa, cr], name="prefer_openalex")
    return ChainedMetadataResolver([cr, oa], name="prefer_crossref")


def get_fulltext_source() -> FulltextSource:
    if _FULLTEXT_OVERRIDE is not None:
        return _FULLTEXT_OVERRIDE
    raw = os.environ.get(_ENV_FULLTEXT_CHAIN, "direct,unpaywall")
    keys = [k.strip().lower() for k in raw.split(",") if k.strip()]
    builders: dict[str, FulltextSource] = {
        "direct": DirectHttpFulltext(),
        "unpaywall": UnpaywallDoiFulltext(),
    }
    chain = [builders[k] for k in keys if k in builders]
    if not chain:
        chain = [DirectHttpFulltext(), UnpaywallDoiFulltext()]
    return ChainedFulltextSource(chain, name="default_fulltext_chain")
