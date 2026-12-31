"""Thin adapter bridging tau2-bench's synchronous LocalAgent to our async LLMClient port.

Why this stays in adapters/tau2/:
- Keeps all tau2-bench message types (AssistantMessage, ToolCall, UserMessage, ToolMessage)
  isolated from our core domain, ports, and LangGraph orchestration.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any

from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

from autonomous_support_agent.ports import LLMClient, ToolDefinition


@dataclass
class Tau2AgentState:
    """Per-trial conversation state managed by tau2's Orchestrator."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_calls_total: int = 0
    tool_calls_valid: int = 0
    escalated: bool = False


class Tau2AgentAdapter(HalfDuplexAgent[Tau2AgentState]):
    """Adapts our swappable LLMClient port to tau2-bench's LocalAgent interface."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        tools: list[Any],
        domain_policy: str,
        runner: asyncio.Runner | None = None,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy)
        self._llm = llm_client
        self._runner = runner
        self._tool_defs = self._convert_tools(tools)
        self._system_prompt = (
            "You are a helpful retail customer support agent. "
            "Follow the policy strictly. Ask for explicit confirmation before "
            "calling any database-modifying tool.\n\n"
            f"<policy>\n{domain_policy}\n</policy>"
        )

    @staticmethod
    def _convert_tools(tools: list[Any]) -> list[ToolDefinition]:
        defs: list[ToolDefinition] = []
        for tool in tools:
            schema = tool.openai_schema
            fn = schema.get("function", schema)
            defs.append(
                ToolDefinition(
                    name=fn["name"],
                    description=fn.get("description") or fn["name"],
                    parameters=fn.get("parameters", {"type": "object", "properties": {}}),
                )
            )
        return defs

    def get_init_state(self, message_history: list[Message] | None = None) -> Tau2AgentState:
        state = Tau2AgentState(
            messages=[{"role": "system", "content": self._system_prompt}]
        )
        if message_history:
            for msg in message_history:
                self._append_tau2_message(state, msg)
        return state

    def generate_next_message(
        self,
        message: Message,
        state: Tau2AgentState,
    ) -> tuple[AssistantMessage, Tau2AgentState]:
        self._append_tau2_message(state, message)

        # Bridge tau2's synchronous Orchestrator loop to our async LLMClient port
        coro = self._llm.generate(state.messages, self._tool_defs)
        turn = self._runner.run(coro) if self._runner is not None else asyncio.run(coro)

        if turn.tool_calls:
            state.tool_calls_total += len(turn.tool_calls)
            if any(tc.tool_name == "transfer_to_human_agents" for tc in turn.tool_calls):
                state.escalated = True

            state.messages.append(
                {
                    "role": "assistant",
                    "content": turn.content or "",
                    "tool_calls": [tc.model_dump() for tc in turn.tool_calls],
                }
            )
            tau2_calls = [
                ToolCall(id=tc.call_id, name=tc.tool_name, arguments=tc.arguments)
                for tc in turn.tool_calls
            ]
            return AssistantMessage(role="assistant", content=turn.content, tool_calls=tau2_calls), state

        reply = turn.content or ""
        state.messages.append({"role": "assistant", "content": reply})
        return AssistantMessage(role="assistant", content=reply), state

    @staticmethod
    def _append_tau2_message(state: Tau2AgentState, message: Message) -> None:
        if isinstance(message, UserMessage):
            state.messages.append({"role": "user", "content": message.content or ""})
        elif isinstance(message, MultiToolMessage):
            for tool_msg in message.tool_messages:
                Tau2AgentAdapter._append_tool_message(state, tool_msg)
        elif isinstance(message, ToolMessage):
            Tau2AgentAdapter._append_tool_message(state, message)

    @staticmethod
    def _append_tool_message(state: Tau2AgentState, message: ToolMessage) -> None:
        if not message.error:
            state.tool_calls_valid += 1
        state.messages.append(
            {
                "role": "tool",
                "tool_call_id": message.id,
                "content": message.content or "",
                "ok": not message.error,
            }
        )
