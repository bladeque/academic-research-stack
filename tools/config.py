from __future__ import annotations

import os
from pathlib import Path

_ENV_DATA = "ACADEMIC_STACK_DATA_DIR"
_ENV_UNPAYWALL = "ACADEMIC_STACK_UNPAYWALL_EMAIL"
_ENV_OPENALEX_MAILTO = "ACADEMIC_STACK_OPENALEX_MAILTO"


def data_dir() -> Path:
    raw = os.environ.get(_ENV_DATA)
    if raw:
        return Path(raw).expanduser().resolve()
    return (Path.home() / ".academic_research_stack").resolve()


def db_path() -> Path:
    return data_dir() / "academic_graph.db"


def downloads_dir() -> Path:
    return data_dir() / "downloads"


def unpaywall_email() -> str:
    return os.environ.get(_ENV_UNPAYWALL, "you@example.com")


def openalex_mailto() -> str:
    return os.environ.get(_ENV_OPENALEX_MAILTO) or unpaywall_email()


def openalex_user_agent() -> str:
    return f"AcademicResearchStack/0.1 (mailto:{openalex_mailto()})"
