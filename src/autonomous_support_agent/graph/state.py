"""LangGraph state definition for the ReAct agent.

Why Pydantic BaseModel over TypedDict:
- Satisfies LangGraph's StateLike bound statically in `ty` without ignore comments.
- Validates state transitions at runtime while keeping `messages` as plain dicts
  for clean JSON/msgpack serialization into PostgreSQL checkpoints in Level 3.
"""

import operator
from typing import Annotated, Any

from pydantic import BaseModel, Field

from autonomous_support_agent.domain import ToolCallRequest


class AgentState(BaseModel):
    """State threaded through LangGraph nodes."""

    # Append-only conversation history (system, user, assistant, tool messages)
    messages: Annotated[list[dict[str, Any]], operator.add] = Field(default_factory=list)
    # Tool calls requested by the most recent LLM turn (overwritten each step)
    pending_tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    # Number of LLM reasoning turns executed in this run
    step_count: int = 0
    # Populated once the agent produces a final user-facing reply or hits max steps
    final_response: str | None = None
