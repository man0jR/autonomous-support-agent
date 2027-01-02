"""ToolClient adapter backed by an MCP v2 Client."""

import logging

from mcp import Client, types

from autonomous_support_agent.domain import ToolCallRequest, ToolCallResult
from autonomous_support_agent.ports import ToolDefinition

logger = logging.getLogger(__name__)

class MCPToolClient:
    """Translates between our domain ToolClient port and an active MCP Client."""

    def __init__(self, client: Client) -> None:
        self._client = client

    async def list_tools(self) -> list[ToolDefinition]:
        response = await self._client.list_tools()
        logger.debug("        [mcp:client] tools/list -> %d tools", len(response.tools))
        return [
            ToolDefinition(
                name=tool.name,
                description=tool.description or "",
                parameters=dict(tool.input_schema),
            )
            for tool in response.tools
        ]

    async def call_tool(self, request: ToolCallRequest) -> ToolCallResult:
        logger.debug(
            "        [mcp:client] tools/call -> %s(%s)",
            request.tool_name,
            request.arguments,
        )
        result = await self._client.call_tool(
            name=request.tool_name,
            arguments=request.arguments,
        )
        text_parts = [
            block.text
            for block in result.content
            if isinstance(block, types.TextContent)
        ]
        output = "\n".join(text_parts)
        is_error = bool(result.is_error)

        return ToolCallResult(
            call_id=request.call_id,
            tool_name=request.tool_name,
            ok=not is_error,
            output=output,
            error_code="mcp_tool_error" if is_error else None,
        )
