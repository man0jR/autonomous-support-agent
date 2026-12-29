"""Unit tests for the minimal LangGraph ReAct loop using scripted fakes."""

from collections.abc import Sequence
from typing import Any

import pytest

from autonomous_support_agent.domain import (
    ToolCallRequest,
    ToolCallResult,
    ToolExecutionError,
)
from autonomous_support_agent.graph import AgentState, build_react_graph
from autonomous_support_agent.ports import ModelTurn, ToolDefinition


class ScriptedLLMClient:
    """Deterministic fake LLM that replays a scripted sequence of ModelTurns."""

    def __init__(self, turns: list[ModelTurn]) -> None:
        self._turns = list(turns)
        self.received_messages: list[list[dict[str, Any]]] = []

    async def generate(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolDefinition],
    ) -> ModelTurn:
        self.received_messages.append(list(messages))
        return self._turns.pop(0)


class FakeToolClient:
    """In-memory tool client supporting normal results and simulated failures."""

    def __init__(self, outputs: dict[str, str | Exception]) -> None:
        self._outputs = outputs
        self.called_requests: list[ToolCallRequest] = []

    async def list_tools(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name="get_order_details",
                description="Fetch order status and items.",
                parameters={"type": "object", "properties": {"order_id": {"type": "string"}}},
            )
        ]

    async def call_tool(self, request: ToolCallRequest) -> ToolCallResult:
        self.called_requests.append(request)
        outcome = self._outputs[request.tool_name]
        if isinstance(outcome, Exception):
            raise outcome
        return ToolCallResult(
            call_id=request.call_id,
            tool_name=request.tool_name,
            ok=True,
            output=outcome,
        )


def _initial_state(user_text: str) -> AgentState:
    return AgentState(messages=[{"role": "user", "content": user_text}])


@pytest.mark.asyncio
async def test_direct_reply_without_tools() -> None:
    llm = ScriptedLLMClient([ModelTurn(content="Hello! How can I help with your order?")])
    tools = FakeToolClient({})
    graph = build_react_graph(llm_client=llm, tool_client=tools)

    result = await graph.ainvoke(_initial_state("Hi"))

    assert result["final_response"] == "Hello! How can I help with your order?"
    assert result["step_count"] == 1
    assert tools.called_requests == []


@pytest.mark.asyncio
async def test_multi_step_tool_call_then_answer() -> None:
    llm = ScriptedLLMClient(
        [
            ModelTurn(
                tool_calls=[
                    ToolCallRequest(
                        call_id="call_1",
                        tool_name="get_order_details",
                        arguments={"order_id": "#W100"},
                    )
                ]
            ),
            ModelTurn(content="Order #W100 is currently pending."),
        ]
    )
    tools = FakeToolClient({"get_order_details": '{"order_id": "#W100", "status": "pending"}'})
    graph = build_react_graph(llm_client=llm, tool_client=tools)

    result = await graph.ainvoke(_initial_state("What is the status of #W100?"))

    assert result["final_response"] == "Order #W100 is currently pending."
    assert result["step_count"] == 2
    assert len(tools.called_requests) == 1
    # Verify the tool observation was fed into the second LLM call
    second_call_roles = [m["role"] for m in llm.received_messages[1]]
    assert second_call_roles == ["user", "assistant", "tool"]


@pytest.mark.asyncio
async def test_tool_error_is_fed_back_for_recovery() -> None:
    llm = ScriptedLLMClient(
        [
            ModelTurn(
                tool_calls=[
                    ToolCallRequest(
                        call_id="call_bad",
                        tool_name="get_order_details",
                        arguments={"order_id": "INVALID"},
                    )
                ]
            ),
            ModelTurn(content="I could not find that order ID. Could you double-check it?"),
        ]
    )
    tools = FakeToolClient({"get_order_details": ToolExecutionError("Order INVALID not found")})
    graph = build_react_graph(llm_client=llm, tool_client=tools)

    result = await graph.ainvoke(_initial_state("Check order INVALID"))

    assert result["final_response"] == "I could not find that order ID. Could you double-check it?"
    tool_msg = llm.received_messages[1][-1]
    assert tool_msg["role"] == "tool"
    assert tool_msg["ok"] is False
    assert "Order INVALID not found" in tool_msg["content"]


@pytest.mark.asyncio
async def test_max_steps_circuit_breaker_stops_infinite_loop() -> None:
    loop_turn = ModelTurn(
        tool_calls=[
            ToolCallRequest(
                call_id="call_loop",
                tool_name="get_order_details",
                arguments={"order_id": "#W100"},
            )
        ]
    )
    llm = ScriptedLLMClient([loop_turn, loop_turn, loop_turn])
    tools = FakeToolClient({"get_order_details": '{"status": "pending"}'})
    graph = build_react_graph(llm_client=llm, tool_client=tools, max_steps=2)

    result = await graph.ainvoke(_initial_state("Loop forever"))

    assert result["step_count"] == 2
    assert len(tools.called_requests) == 1
    assert "maximum number of reasoning steps" in (result["final_response"] or "")
