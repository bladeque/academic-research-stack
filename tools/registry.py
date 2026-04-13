from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

type ToolHandler = Callable[..., dict[str, Any]]
type JsonSchema = dict[str, Any]


@dataclass(slots=True, frozen=True)
class ToolSpec:
    name: str
    toolset: str
    schema: JsonSchema
    handler: ToolHandler
    emoji: str


class ToolRegistry:
    """Registers named handlers and JSON-schema metadata for agent tool loops."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        *,
        name: str,
        toolset: str,
        schema: JsonSchema,
        handler: ToolHandler,
        emoji: str = "",
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Duplicate tool registration: {name}")
        self._tools[name] = ToolSpec(
            name=name, toolset=toolset, schema=schema, handler=handler, emoji=emoji
        )

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def all_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def by_toolset(self, toolset: str) -> list[ToolSpec]:
        return [t for t in self._tools.values() if t.toolset == toolset]

    def invoke(
        self, name: str, args: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            return tool_error(f"Unknown tool: {name}")
        return spec.handler(dict(args or {}), **kwargs)

    def openai_tools(self) -> list[dict[str, Any]]:
        """Shape suitable for OpenAI-compatible `tools=[...]` chat completions APIs."""
        out: list[dict[str, Any]] = []
        for t in self.all_specs():
            desc = str(t.schema.get("description", t.name))
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": desc,
                        "parameters": t.schema,
                    },
                }
            )
        return out


def tool_result(*, success: bool = True, **payload: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"success": success}
    out.update(payload)
    return out


def tool_error(message: str, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"success": False, "error": message}
    out.update(extra)
    return out


registry = ToolRegistry()
