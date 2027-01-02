"""Minimal LangGraph ReAct state machine.

Flow:
    START -> reason -> (tool calls & under limit?) -> execute_tools -> reason
                    -> (tool calls & at limit?)    -> max_steps_fallback -> END
                    -> (no tool calls)             -> END
"""

import asyncio
import logging
import time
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

logger = logging.getLogger(__name__)


def _preview(text: str | None, limit: int = 72) -> str:
    if not text:
        return ""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else f"{flat[:limit]}..."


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
        step = state.step_count + 1
        tools = await tool_client.list_tools()
        turn = await llm_client.generate(state.messages, tools)

        if turn.tool_calls:
            all_read_only = all(
                get_tool_risk(tc.tool_name) == ToolRiskClass.READ_ONLY
                for tc in turn.tool_calls
            )
            mode = "PARALLEL" if len(turn.tool_calls) > 1 and all_read_only else "SEQUENTIAL"
            summary = [
                f"{tc.tool_name}({get_tool_risk(tc.tool_name).value})"
                for tc in turn.tool_calls
            ]
            logger.debug(
                "  [graph] node=reason step=%d -> pending=%d %s -> route=execute_tools (%s)",
                step,
                len(turn.tool_calls),
                summary,
                mode,
            )
        else:
            logger.debug(
                "  [graph] node=reason step=%d -> no tool calls -> route=END | reply=%r",
                step,
                _preview(turn.content),
            )

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": turn.content or "",
        }
        if turn.tool_calls:
            assistant_msg["tool_calls"] = [tc.model_dump() for tc in turn.tool_calls]

        return {
            "messages": [assistant_msg],
            "pending_tool_calls": list(turn.tool_calls),
            "step_count": step,
            "final_response": None if turn.tool_calls else (turn.content or ""),
        }


    async def _run_single_tool(req: ToolCallRequest) -> dict[str, Any]:
        risk = get_tool_risk(req.tool_name).value
        started = time.perf_counter()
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
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.debug(
            "      [tool:%s] %s(%s) -> ok=%s (%.1fms)",
            risk,
            req.tool_name,
            req.arguments,
            result.ok,
            elapsed_ms,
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
            tool_messages = list(
                await asyncio.gather(*(_run_single_tool(req) for req in pending))
            )
        else:
            tool_messages = [await _run_single_tool(req) for req in pending]

        logger.debug(
            "  [graph] node=execute_tools -> returned %d tool msg(s) -> route=reason",
            len(tool_messages),
        )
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
