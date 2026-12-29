"""Port protocols decoupling orchestration from LLM providers and tool transports.

Why Protocol over ABC:
- Structural subtyping lets test doubles and future adapters (MCP, OpenAI, tau2)
  satisfy these contracts without inheriting from a shared base class.
"""

from collections.abc import Sequence
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from autonomous_support_agent.domain import ToolCallRequest, ToolCallResult


class ToolDefinition(BaseModel):
    """Transport-agnostic tool schema exposed to the LLM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)


class ModelTurn(BaseModel):
    """Normalized output from a single LLM generation step.

    In tau2-bench's half-duplex loop, an agent emits either tool calls OR a
    user-facing message. Keeping both fields explicit makes routing deterministic.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str | None = None
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)


class ToolClient(Protocol):
    """Boundary for discovering and invoking domain tools (in-memory now, MCP in Level 2)."""

    async def list_tools(self) -> list[ToolDefinition]: ...

    async def call_tool(self, request: ToolCallRequest) -> ToolCallResult: ...


class LLMClient(Protocol):
    """Boundary for calling any chat/reasoning model behind a uniform contract."""

    async def generate(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolDefinition],
    ) -> ModelTurn: ...
