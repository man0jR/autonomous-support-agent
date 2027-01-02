"""MCP v2 server exposing tau2-bench Retail tools over the standard MCP protocol."""

from typing import Any

from mcp import types
from mcp.server import Server, ServerRequestContext
from tau2.data_model.message import ToolCall as Tau2ToolCall


def create_retail_mcp_server(env: Any, name: str = "retail-support-mcp") -> Server:
    """Wrap a tau2-bench Retail Environment in an MCP v2 low-level Server."""
    mcp_tools = [
        types.Tool(
            name=t.name,
            description=t.openai_schema["function"].get("description", ""),
            input_schema=t.openai_schema["function"].get(
                "parameters", {"type": "object", "properties": {}}
            ),
        )
        for t in env.get_tools()
    ]

    async def handle_list_tools(
        ctx: ServerRequestContext[Any],
        params: types.PaginatedRequestParams | None,
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=list(mcp_tools))

    async def handle_call_tool(
        ctx: ServerRequestContext[Any],
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult:
        tau2_call = Tau2ToolCall(
            id=f"mcp_{params.name}",
            name=params.name,
            arguments=params.arguments or {},
        )
        tool_msg = env.get_response(tau2_call)
        output = tool_msg.content or ""

        return types.CallToolResult(
            content=[types.TextContent(type="text", text=output)],
            is_error=bool(tool_msg.error),
        )

    return Server(
        name,
        on_list_tools=handle_list_tools,
        on_call_tool=handle_call_tool,
    )
