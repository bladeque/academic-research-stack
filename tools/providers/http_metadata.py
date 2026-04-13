from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential_jitter

from tools.config import openalex_user_agent
from tools.providers.models import ResolvedWork
from tools.providers.protocols import MetadataResolver

logger = logging.getLogger(__name__)


def _httpx_headers() -> dict[str, str]:
    return {
        "User-Agent": openalex_user_agent(),
        "Accept": "application/json",
    }


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(initial=0.5, max=8),
    reraise=True,
)
def _get_json(url: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
    with httpx.Client(timeout=45.0, headers=_httpx_headers()) as client:
        r = client.get(url, params=params)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()


def _authors_from_crossref(msg: dict[str, Any]) -> str:
    authors = msg.get("author") or []
    parts: list[str] = []
    for a in authors[:25]:
        fam = a.get("family") or ""
        giv = a.get("given") or ""
        if fam and giv:
            parts.append(f"{giv} {fam}".strip())
        elif fam:
            parts.append(fam)
    return "; ".join(parts)


def _year_from_parts(msg: dict[str, Any]) -> int | None:
    issued = msg.get("issued", {}).get("date-parts") or []
    if issued and issued[0]:
        try:
            return int(issued[0][0])
        except (TypeError, ValueError, IndexError):
            return None
    for key in ("published-print", "published-online", "created"):
        d = msg.get(key, {}).get("date-parts") or []
        if d and d[0]:
            try:
                return int(d[0][0])
            except (TypeError, ValueError, IndexError):
                continue
    return None


def _authors_from_openalex(authorships: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for a in authorships[:25]:
        au = a.get("author") or {}
        name = au.get("display_name") or ""
        if name:
            parts.append(name)
    return "; ".join(parts)


def _year_openalex(w: dict[str, Any]) -> int | None:
    y = w.get("publication_year")
    if isinstance(y, int):
        return y
    return None


def _reconstruct_abstract(inv: dict[str, list[int]]) -> str:
    positions: list[tuple[int, str]] = []
    for word, idxs in inv.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort(key=lambda x: x[0])
    return " ".join(w for _, w in positions).strip()


class CrossrefHTTPMetadata(MetadataResolver):
    name = "crossref"

    def resolve_by_doi(self, doi: str) -> ResolvedWork | None:
        url = f"https://api.crossref.org/works/{quote(doi, safe='')}"
        data = _get_json(url)
        if not data or "message" not in data:
            return None
        msg = data["message"]
        title_list = msg.get("title") or []
        title = title_list[0] if title_list else ""
        if not title:
            return None
        return ResolvedWork(
            title=title.strip(),
            authors_display=_authors_from_crossref(msg),
            year=_year_from_parts(msg),
            doi=(msg.get("DOI") or doi).lower().strip(),
            abstract=None,
        )

    def resolve_by_title(self, title: str) -> ResolvedWork | None:
        return None


class OpenAlexHTTPMetadata(MetadataResolver):
    name = "openalex"

    def resolve_by_doi(self, doi: str) -> ResolvedWork | None:
        clean = doi.replace("https://doi.org/", "").strip()
        url = "https://api.openalex.org/works"
        data = _get_json(url, params={"filter": f"doi:{clean}"})
        if not data:
            return None
        results = data.get("results") or []
        if not results:
            return None
        w = results[0]
        title = (w.get("display_name") or w.get("title") or "").strip()
        if not title:
            return None
        oid = w.get("id") or ""
        if isinstance(oid, str) and oid.startswith("https://openalex.org/"):
            oid = oid.rsplit("/", 1)[-1]
        abstract_inv = w.get("abstract_inverted_index")
        abstract: str | None = None
        if isinstance(abstract_inv, dict):
            abstract = _reconstruct_abstract(abstract_inv)
        venue = w.get("host_venue") or w.get("primary_location") or {}
        vname = None
        if isinstance(venue, dict):
            src = venue.get("source") or {}
            if isinstance(src, dict):
                vname = src.get("display_name")
        return ResolvedWork(
            title=title,
            authors_display=_authors_from_openalex(w.get("authorships") or []),
            year=_year_openalex(w),
            doi=(w.get("doi") or clean).lower().strip(),
            openalex_id=str(oid) if oid else None,
            abstract=abstract,
            venue_hint=vname,
        )

    def _work_dict_to_resolved(self, w: dict[str, Any]) -> ResolvedWork | None:
        t = (w.get("display_name") or "").strip()
        if not t:
            return None
        oid = w.get("id") or ""
        if isinstance(oid, str) and "openalex.org/" in oid:
            oid = oid.rsplit("/", 1)[-1]
        abstract_inv = w.get("abstract_inverted_index")
        abstract: str | None = None
        if isinstance(abstract_inv, dict):
            abstract = _reconstruct_abstract(abstract_inv)
        return ResolvedWork(
            title=t,
            authors_display=_authors_from_openalex(w.get("authorships") or []),
            year=_year_openalex(w),
            doi=(w.get("doi") or "").lower().strip() or None,
            openalex_id=str(oid) if oid else None,
            abstract=abstract,
        )

    def search_by_title_many(self, title: str, per_page: int = 5) -> list[ResolvedWork]:
        url = "https://api.openalex.org/works"
        data = _get_json(
            url,
            params={
                "search": title[:350],
                "per_page": per_page,
            },
        )
        if not data:
            return []
        out: list[ResolvedWork] = []
        for w in data.get("results") or []:
            rw = self._work_dict_to_resolved(w)
            if rw:
                out.append(rw)
        return out

    def resolve_by_title(self, title: str) -> ResolvedWork | None:
        cands = self.search_by_title_many(title, per_page=5)
        return cands[0] if cands else None


class ChainedMetadataResolver:
    """Try providers in order until one returns a work."""

    def __init__(self, providers: list[MetadataResolver], name: str = "chain") -> None:
        self._providers = providers
        self.name = name

    def resolve_by_doi(self, doi: str) -> ResolvedWork | None:
        for p in self._providers:
            w = p.resolve_by_doi(doi)
            if w:
                return w
        return None

    def resolve_by_title(self, title: str) -> ResolvedWork | None:
        for p in self._providers:
            w = p.resolve_by_title(title)
            if w:
                return w
        return None
