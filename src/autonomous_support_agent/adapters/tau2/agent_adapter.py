"""Thin driving adapter bridging tau2-bench's HalfDuplexAgent to our LangGraph."""

import asyncio
import logging
from typing import Any

from pydantic import BaseModel, Field
from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.message import ToolCall as Tau2ToolCall

from autonomous_support_agent.graph import AgentState, build_react_graph
from autonomous_support_agent.ports import LLMClient, ToolClient

logger = logging.getLogger(__name__)

class Tau2AgentState(BaseModel):
    """Per-simulation state carried across tau2-bench outer conversation turns."""

    messages: list[dict[str, Any]] = Field(default_factory=list)
    tau2_transcript: list[Message] = Field(default_factory=list)
    outer_turn: int = 0
    tool_calls_total: int = 0
    tool_calls_valid: int = 0
    escalated: bool = False


class Tau2AgentAdapter(HalfDuplexAgent[Tau2AgentState]):
    """Delegates the entire inner ReAct loop to our compiled LangGraph."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        tool_client: ToolClient,
        tools: list[Any],
        domain_policy: str,
        max_steps: int = 15,
        aeloop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy)
        # Tell tau2's Orchestrator to terminate cleanly with AGENT_STOP right after
        # executing transfer_to_human_agents, instead of re-invoking generate_next_message.
        self.additional_stop_tool_names = frozenset({"transfer_to_human_agents"})
        self._domain_policy = domain_policy
        self._aeloop = aeloop
        self._graph = build_react_graph(
            llm_client=llm_client,
            tool_client=tool_client,
            max_steps=max_steps,
        )

    def get_init_state(self, message_history: list[Message] | None = None) -> Tau2AgentState:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._domain_policy}
        ]
        transcript: list[Message] = []
        for msg in message_history or []:
            transcript.append(msg)
            if isinstance(msg, AssistantMessage) and msg.content:
                messages.append({"role": "assistant", "content": msg.content})
            elif isinstance(msg, UserMessage) and msg.content:
                messages.append({"role": "user", "content": msg.content})
        return Tau2AgentState(messages=messages, tau2_transcript=transcript)

    def generate_next_message(
        self, message: Message, state: Tau2AgentState
    ) -> tuple[AssistantMessage, Tau2AgentState]:
        if isinstance(message, UserMessage):
            state.outer_turn += 1
            text = message.content or ""
            logger.debug(
                "\n[OUTER TURN %d] USER -> AGENT: %r", state.outer_turn, text
            )
            state.messages.append({"role": "user", "content": message.content or ""})
            state.tau2_transcript.append(message)

        prev_len = len(state.messages)
        graph_input = AgentState(messages=list(state.messages))
        coro = self._graph.ainvoke(graph_input)
        result = (
            asyncio.run_coroutine_threadsafe(coro, self._aeloop).result()
            if self._aeloop is not None
            else asyncio.run(coro)
        )

        new_messages: list[dict[str, Any]] = result["messages"][prev_len:]
        state.messages = list(result["messages"])

        final_reply = ""
        transfer_call: Tau2ToolCall | None = None

        for msg in new_messages:
            role = msg["role"]
            if role == "assistant":
                raw_calls = msg.get("tool_calls") or []
                if raw_calls:
                    tau2_calls = [
                        Tau2ToolCall(
                            id=tc["call_id"],
                            name=tc["tool_name"],
                            arguments=tc.get("arguments", {}),
                        )
                        for tc in raw_calls
                    ]
                    state.tool_calls_total += len(tau2_calls)
                    for tc in tau2_calls:
                        if tc.name == "transfer_to_human_agents":
                            state.escalated = True
                            transfer_call = tc
                    state.tau2_transcript.append(
                        AssistantMessage(
                            role="assistant",
                            content=msg.get("content") or None,
                            tool_calls=tau2_calls,
                        )
                    )
                else:
                    final_reply = msg.get("content") or ""
                    state.tau2_transcript.append(
                        AssistantMessage(role="assistant", content=final_reply)
                    )
            elif role == "tool":
                ok = bool(msg.get("ok", True))
                if ok:
                    state.tool_calls_valid += 1
                state.tau2_transcript.append(
                    ToolMessage(
                        id=msg["tool_call_id"],
                        role="tool",
                        content=msg.get("content", ""),
                        error=not ok,
                    )
                )
        if transfer_call is not None:
            reply_preview = f"TRANSFER({transfer_call.arguments})"
        else:
            reply_preview = " ".join(final_reply.split())

        logger.debug(
            "[OUTER TURN %d] AGENT -> USER: %r (cumulative tools: %d/%d)",
            state.outer_turn,
            reply_preview,
            state.tool_calls_valid,
            state.tool_calls_total,
        )
        if transfer_call is not None:
            return (
                AssistantMessage(role="assistant", tool_calls=[transfer_call]),
                state,
            )

        return AssistantMessage(role="assistant", content=final_reply), state
