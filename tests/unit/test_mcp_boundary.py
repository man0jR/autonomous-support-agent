"""Integration tests for the MCP v2 server <-> MCPToolClient boundary."""

from dataclasses import dataclass
from typing import Any

import pytest
from mcp import Client

from autonomous_support_agent.adapters.mcp import (
    MCPToolClient,
    create_retail_mcp_server,
)
from autonomous_support_agent.domain import ToolCallRequest


@dataclass
class _FakeTau2Tool:
    name: str
    openai_schema: dict[str, Any]


@dataclass
class _FakeToolMsg:
    content: str
    error: bool = False


class _FakeRetailEnv:
    def get_tools(self) -> list[_FakeTau2Tool]:
        return [
            _FakeTau2Tool(
                name="get_order_details",
                openai_schema={
                    "function": {
                        "description": "Fetch order details by ID.",
                        "parameters": {
                            "type": "object",
                            "properties": {"order_id": {"type": "string"}},
                            "required": ["order_id"],
                        },
                    }
                },
            )
        ]

    def get_response(self, tool_call: Any) -> _FakeToolMsg:
        order_id = tool_call.arguments.get("order_id")
        if order_id == "#W123":
            return _FakeToolMsg(content='{"order_id": "#W123", "status": "delivered"}')
        return _FakeToolMsg(content="Error: order not found", error=True)


@pytest.mark.asyncio
async def test_mcp_list_tools_and_call_tool_roundtrip() -> None:
    server = create_retail_mcp_server(_FakeRetailEnv())
    async with Client(server) as mcp_client:
        tool_client = MCPToolClient(mcp_client)

        tools = await tool_client.list_tools()
        assert len(tools) == 1
        assert tools[0].name == "get_order_details"
        assert "order_id" in tools[0].parameters["properties"]

        ok_res = await tool_client.call_tool(
            ToolCallRequest(
                call_id="call_1",
                tool_name="get_order_details",
                arguments={"order_id": "#W123"},
            )
        )
        assert ok_res.ok is True
        assert ok_res.error_code is None
        assert '"status": "delivered"' in ok_res.output


@pytest.mark.asyncio
async def test_mcp_propagates_structured_tool_errors() -> None:
    server = create_retail_mcp_server(_FakeRetailEnv())
    async with Client(server) as mcp_client:
        tool_client = MCPToolClient(mcp_client)

        err_res = await tool_client.call_tool(
            ToolCallRequest(
                call_id="call_2",
                tool_name="get_order_details",
                arguments={"order_id": "#MISSING"},
            )
        )
        assert err_res.ok is False
        assert err_res.error_code == "mcp_tool_error"
        assert "order not found" in err_res.output
