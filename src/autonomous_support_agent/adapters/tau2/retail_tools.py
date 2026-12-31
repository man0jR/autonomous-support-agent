"""Adapter exposing a tau2-bench Retail Environment through our ToolClient port.

Why this boundary matters:
- Each benchmark trial constructs a fresh tau2 Environment (isolated in-memory DB).
- Wrapping it behind ToolClient keeps our LangGraph ReAct loop completely unaware
  of tau2-bench internals and lets us swap in an MCP client later.
"""

import json
from typing import Any

from autonomous_support_agent.domain import (
    ToolCallRequest,
    ToolCallResult,
    ToolExecutionError,
)
from autonomous_support_agent.ports import ToolDefinition


class Tau2RetailToolClient:
    """Implements ToolClient by delegating to a tau2-bench Environment instance."""

    def __init__(self, environment: Any) -> None:
        self._env = environment
        self._tool_defs: list[ToolDefinition] = self._extract_tool_definitions()

    def _extract_tool_definitions(self) -> list[ToolDefinition]:
        """Convert tau2-bench tool schemas into transport-agnostic ToolDefinitions."""
        definitions: list[ToolDefinition] = []
        for tool in self._env.get_tools():
            schema = tool.openai_schema
            fn = schema.get("function", schema)
            definitions.append(
                ToolDefinition(
                    name=fn["name"],
                    description=fn.get("description") or fn["name"],
                    parameters=fn.get("parameters", {"type": "object", "properties": {}}),
                )
            )
        return definitions

    async def list_tools(self) -> list[ToolDefinition]:
        return list(self._tool_defs)

    async def call_tool(self, request: ToolCallRequest) -> ToolCallResult:
        """Execute a tool against the trial's in-memory Retail DB."""
        try:
            raw_output = self._env.use_tool(request.tool_name, **request.arguments)
        except Exception as exc:
            # Surface tool/argument errors cleanly so the ReAct loop can self-correct
            raise ToolExecutionError(f"{request.tool_name} failed: {exc}") from exc

        output_str = raw_output if isinstance(raw_output, str) else json.dumps(raw_output)
        return ToolCallResult(
            call_id=request.call_id,
            tool_name=request.tool_name,
            ok=True,
            output=output_str,
        )
