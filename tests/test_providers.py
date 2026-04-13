from __future__ import annotations

from tools.providers.callbacks import CallbackMetadataResolver
from tools.providers.factory import get_metadata_resolver, set_metadata_resolver
from tools.providers.http_metadata import ChainedMetadataResolver, CrossrefHTTPMetadata
from tools.providers.models import ResolvedWork


def test_metadata_override_roundtrip() -> None:
    fake = CallbackMetadataResolver(
        "mcp_stub",
        on_doi=lambda d: ResolvedWork(title="Test", doi=d.lower().strip()),
    )
    set_metadata_resolver(fake)
    try:
        r = get_metadata_resolver()
        w = r.resolve_by_doi("10.1000/182")
        assert w is not None
        assert w.title == "Test"
    finally:
        set_metadata_resolver(None)


def test_chained_prefers_first_hit() -> None:
    a = CallbackMetadataResolver(
        "a",
        on_doi=lambda d: None,
    )
    b = CallbackMetadataResolver(
        "b",
        on_doi=lambda d: ResolvedWork(title="from_b", doi=d),
    )
    chain = ChainedMetadataResolver([a, b])
    w = chain.resolve_by_doi("10.1/x")
    assert w is not None
    assert w.title == "from_b"


def test_crossref_has_no_title_search() -> None:
    cr = CrossrefHTTPMetadata()
    assert cr.resolve_by_title("anything") is None
