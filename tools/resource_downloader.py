import logging
from pathlib import Path

from tools.providers.factory import get_fulltext_source
from tools.registry import registry, tool_error, tool_result

logger = logging.getLogger(__name__)


def download_resource(url: str, destination_path: str) -> dict:
    """
    Fetches full text using the configured FulltextSource chain (default: direct HTTP then Unpaywall for DOIs).
    Override with set_fulltext_source() for MCP (e.g. Anna's Archive) integration.
    """
    try:
        dest = Path(destination_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = get_fulltext_source()
        raw = src.fetch(url, str(dest))
        if isinstance(raw, dict) and raw.get("success"):
            return tool_result(
                success=True,
                path=raw.get("path", str(dest)),
                source=raw.get("source", src.name),
            )
        err = (raw or {}).get("error", "download failed")
        return tool_result(success=False, error=str(err))
    except Exception as e:
        logger.exception("Error downloading %s", url)
        return tool_error(str(e))


def handle_download(args, **kwargs):
    url = args.get("url")
    dest = args.get("destination_path")

    if not url or not dest:
        return tool_error("Missing 'url' or 'destination_path' arguments")

    return download_resource(url, dest)


# Tool Registry
registry.register(
    name="download_academic_resource",
    toolset="academic_engine",
    schema={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Direct URL or DOI of the paper to download"},
            "destination_path": {"type": "string", "description": "Absolute path where the file should be saved"},
        },
        "required": ["url", "destination_path"],
        "description": "Downloads academic papers: direct HTTPS URL, or DOI resolved via Unpaywall when possible.",
    },
    handler=handle_download,
    emoji="📥"
)
