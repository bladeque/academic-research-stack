from __future__ import annotations

import pytest

from tools.registry import ToolRegistry, tool_error, tool_result


def test_tool_result_merges_success() -> None:
    r = tool_result(success=True, paper_id=3)
    assert r == {"success": True, "paper_id": 3}


def test_tool_error_includes_message() -> None:
    r = tool_error("bad")
    assert r["success"] is False
    assert r["error"] == "bad"


def test_register_and_invoke() -> None:
    reg = ToolRegistry()

    def handle(args, **kwargs):
        return tool_result(success=True, x=args.get("n", 0))

    reg.register(
        name="demo",
        toolset="test",
        schema={"type": "object", "description": "demo tool"},
        handler=handle,
    )
    assert reg.invoke("demo", {"n": 2}) == {"success": True, "x": 2}


def test_invoke_unknown_tool() -> None:
    reg = ToolRegistry()
    r = reg.invoke("missing", {})
    assert r["success"] is False
    assert "Unknown tool" in r["error"]


def test_duplicate_registration_raises() -> None:
    reg = ToolRegistry()

    def h(args, **kwargs):
        return tool_result(success=True)

    reg.register(
        name="x", toolset="t", schema={"type": "object"}, handler=h
    )
    with pytest.raises(ValueError, match="Duplicate"):
        reg.register(
            name="x", toolset="t", schema={"type": "object"}, handler=h
        )


def test_openai_tools_shape() -> None:
    reg = ToolRegistry()

    def h(args, **kwargs):
        return tool_result(success=True)

    reg.register(
        name="demo",
        toolset="test",
        schema={
            "type": "object",
            "description": "Does something",
            "properties": {"a": {"type": "integer"}},
        },
        handler=h,
    )
    tools = reg.openai_tools()
    assert len(tools) == 1
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "demo"
    assert tools[0]["function"]["parameters"]["type"] == "object"
