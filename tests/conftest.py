from __future__ import annotations

import tempfile

import pytest


@pytest.fixture(autouse=True)
def isolated_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setenv("ACADEMIC_STACK_DATA_DIR", d)
        yield
