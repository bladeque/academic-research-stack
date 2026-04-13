from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential_jitter

from tools.config import unpaywall_email
from tools.providers.protocols import FulltextSource

logger = logging.getLogger(__name__)


class DirectHttpFulltext(FulltextSource):
    name = "direct_http"

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=0.3, max=4),
        reraise=True,
    )
    def fetch(self, url_or_doi: str, destination_path: str | Path) -> dict[str, Any]:
        dest = Path(destination_path)
        if not (
            url_or_doi.startswith("http://") or url_or_doi.startswith("https://")
        ):
            return {"success": False, "error": "direct_http expects an http(s) URL"}
        dest.parent.mkdir(parents=True, exist_ok=True)
        with httpx.Client(
            timeout=60.0,
            headers={"User-Agent": "AcademicResearchStack/0.1"},
            follow_redirects=True,
        ) as client:
            with client.stream("GET", url_or_doi) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_bytes(chunk_size=65_536):
                        f.write(chunk)
        return {"success": True, "path": str(dest), "source": self.name}


class UnpaywallDoiFulltext(FulltextSource):
    name = "unpaywall"

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=0.5, max=8),
        reraise=True,
    )
    def fetch(self, url_or_doi: str, destination_path: str | Path) -> dict[str, Any]:
        dest = Path(destination_path)
        doi = url_or_doi.strip()
        if not doi.startswith("10.") and not doi.startswith("http"):
            doi = f"10.{doi}" if doi else doi
        if not doi.startswith("10."):
            return {"success": False, "error": "unpaywall expects a DOI"}
        uw_url = f"https://api.unpaywall.org/v2/{doi}?email={unpaywall_email()}"
        with httpx.Client(timeout=30.0) as client:
            uw = client.get(uw_url)
            if uw.status_code != 200:
                return {
                    "success": False,
                    "error": f"Unpaywall HTTP {uw.status_code}",
                }
            uw_data = uw.json()
            oa_url = uw_data.get("best_oa_location", {}).get("url_for_pdf")
            if not oa_url:
                return {
                    "success": False,
                    "error": f"DOI {doi} has no OA PDF in Unpaywall",
                }
            dest.parent.mkdir(parents=True, exist_ok=True)
            with client.stream("GET", oa_url, timeout=60.0) as pdf_r:
                pdf_r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in pdf_r.iter_bytes(chunk_size=8192):
                        f.write(chunk)
        return {"success": True, "path": str(dest), "source": self.name}


class ChainedFulltextSource:
    """Try each source until one reports success."""

    def __init__(self, sources: list[FulltextSource], name: str = "fulltext_chain") -> None:
        self._sources = sources
        self.name = name

    def fetch(self, url_or_doi: str, destination_path: str | Path) -> dict[str, Any]:
        last: dict[str, Any] = {"success": False, "error": "no fulltext providers"}
        for s in self._sources:
            try:
                last = s.fetch(url_or_doi, destination_path)
                if isinstance(last, dict) and last.get("success"):
                    return last
            except Exception as e:
                logger.warning("Fulltext provider %s failed: %s", s.name, e)
                last = {"success": False, "error": str(e)}
        return last
