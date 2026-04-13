"""Academic research tools for agent runtimes. Importing this package registers all tools."""

from __future__ import annotations

from tools import academic_graph  # noqa: F401
from tools import discovery_tools  # noqa: F401
from tools import expansion_loop  # noqa: F401
from tools import landscape_analyzer  # noqa: F401
from tools import pdf_analyzer  # noqa: F401
from tools import resource_downloader  # noqa: F401
from tools.registry import registry, tool_error, tool_result

__all__ = ["registry", "tool_error", "tool_result"]
