"""ToolClient adapter wrapping tau2-bench's Retail Environment."""

from typing import Any

from tau2.data_model.message import ToolCall as Tau2ToolCall

from autonomous_support_agent.domain import ToolCallRequest, ToolCallResult
from autonomous_support_agent.ports import ToolDefinition


class Tau2EnvToolClient:
    """Executes tool calls directly against a tau2-bench Environment."""

    def __init__(self, env: Any) -> None:
        self._env = env
        self._tool_defs = [
            ToolDefinition(
                name=t.name,
                description=t.openai_schema["function"].get("description", ""),
                parameters=t.openai_schema["function"].get("parameters", {}),
            )
            for t in env.get_tools()
        ]

    async def list_tools(self) -> list[ToolDefinition]:
        return list(self._tool_defs)

    async def call_tool(self, request: ToolCallRequest) -> ToolCallResult:
        tau2_call = Tau2ToolCall(
            id=request.call_id,
            name=request.tool_name,
            arguments=request.arguments,
        )
        tool_msg = self._env.get_response(tau2_call)
        return ToolCallResult(
            call_id=request.call_id,
            tool_name=request.tool_name,
            ok=not bool(tool_msg.error),
            output=tool_msg.content or "",
            error_code="tau2_tool_error" if tool_msg.error else None,
        )
