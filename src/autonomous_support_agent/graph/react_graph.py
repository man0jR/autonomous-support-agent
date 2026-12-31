"""Minimal LangGraph ReAct state machine.

Flow:
    START -> reason -> (tool calls & under limit?) -> execute_tools -> reason
                    -> (tool calls & at limit?)    -> max_steps_fallback -> END
                    -> (no tool calls)             -> END
"""

import asyncio
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from autonomous_support_agent.domain import ToolCallResult, ToolExecutionError
from autonomous_support_agent.domain.models import (
    ToolCallRequest,
    ToolRiskClass,
    get_tool_risk,
)
from autonomous_support_agent.graph.state import AgentState
from autonomous_support_agent.ports import LLMClient, ToolClient


def build_react_graph(
    *,
    llm_client: LLMClient,
    tool_client: ToolClient,
    max_steps: int = 15,
    checkpointer: Any = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Assemble and compile the ReAct graph with injected ports.

    Dependency injection here keeps the graph identical across unit tests,
    tau2-bench evaluations, and the production FastAPI service.
    """

    async def reason_node(state: AgentState) -> dict[str, Any]:
        tools = await tool_client.list_tools()
        turn = await llm_client.generate(state.messages, tools)
        next_step = state.step_count + 1

        if turn.tool_calls:
            # Record assistant tool-call intent in standard message format
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": turn.content or "",
                "tool_calls": [tc.model_dump() for tc in turn.tool_calls],
            }
            return {
                "messages": [assistant_msg],
                "pending_tool_calls": turn.tool_calls,
                "step_count": next_step,
            }

        reply = turn.content or ""
        return {
            "messages": [{"role": "assistant", "content": reply}],
            "pending_tool_calls": [],
            "step_count": next_step,
            "final_response": reply,
        }

    async def _run_single_tool(req: ToolCallRequest) -> dict[str, Any]:
        try:
            result = await tool_client.call_tool(req)
        except ToolExecutionError as exc:
            result = ToolCallResult(
                call_id=req.call_id,
                tool_name=req.tool_name,
                ok=False,
                output=str(exc),
                error_code="tool_execution_error",
            )
        return {
            "role": "tool",
            "tool_call_id": result.call_id,
            "name": result.tool_name,
            "content": result.output,
            "ok": result.ok,
        }

    async def execute_tools_node(state: AgentState) -> dict[str, Any]:
        pending = state.pending_tool_calls
        all_read_only = all(
            get_tool_risk(req.tool_name) == ToolRiskClass.READ_ONLY for req in pending
        )

        if len(pending) > 1 and all_read_only:
            tool_messages = list(await asyncio.gather(*(_run_single_tool(req) for req in pending)))
        else:
            tool_messages = [await _run_single_tool(req) for req in pending]

        return {
            "messages": tool_messages,
            "pending_tool_calls": [],
        }

    async def max_steps_fallback_node(state: AgentState) -> dict[str, Any]:
        fallback = (
            "I reached the maximum number of reasoning steps for this request. "
            "Let me transfer you to a human agent for further assistance."
        )
        return {
            "messages": [{"role": "assistant", "content": fallback}],
            "pending_tool_calls": [],
            "final_response": fallback,
        }

    def route_after_reason(
        state: AgentState,
    ) -> Literal["execute_tools", "max_steps_fallback", "__end__"]:
        if not state.pending_tool_calls:
            return "__end__"
        if state.step_count >= max_steps:
            return "max_steps_fallback"
        return "execute_tools"

    builder = StateGraph(AgentState)
    builder.add_node("reason", reason_node)
    builder.add_node("execute_tools", execute_tools_node)
    builder.add_node("max_steps_fallback", max_steps_fallback_node)

    builder.add_edge(START, "reason")
    builder.add_conditional_edges(
        "reason",
        route_after_reason,
        {
            "execute_tools": "execute_tools",
            "max_steps_fallback": "max_steps_fallback",
            "__end__": END,
        },
    )
    builder.add_edge("execute_tools", "reason")
    builder.add_edge("max_steps_fallback", END)

    return builder.compile(checkpointer=checkpointer)
