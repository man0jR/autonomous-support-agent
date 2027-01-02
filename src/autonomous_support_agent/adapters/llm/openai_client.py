"""OpenAI Responses API adapter implementing the LLMClient port.

This is the only module permitted to import the `openai` SDK. Using `/v1/responses`
enables multi-turn reasoning (`reasoning_effort`) across tool calls on models
like `gpt-6-luna`.
"""

import json
from collections.abc import Sequence
from typing import Any

from openai import AsyncOpenAI

from autonomous_support_agent.config import AppSettings
from autonomous_support_agent.domain import (
    ConfigurationError,
    ToolCallRequest,
    ToolExecutionError,
)
from autonomous_support_agent.ports import ModelTurn, ToolDefinition


class OpenAILLMClient:
    """Async OpenAI Responses API adapter supporting reasoning models like gpt-6-luna."""

    def __init__(self, settings: AppSettings, client: Any = None) -> None:
        self._model = settings.llm_model
        self._reasoning_effort = settings.llm_reasoning_effort
        self._parallel_tool_calls = settings.llm_parallel_tool_calls

        if client is not None:
            # Allows unit tests to inject a lightweight fake without network calls
            self._client = client
            return

        if settings.openai_api_key is None:
            raise ConfigurationError(
                "OPENAI_API_KEY is required when initializing OpenAILLMClient."
            )

        self._client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())

    async def aclose(self) -> None:
        """Close the underlying AsyncOpenAI HTTP connection pool."""
        await self._client.close()

    async def generate(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolDefinition],
    ) -> ModelTurn:
        """Translate internal messages/tools to Responses API format and return a ModelTurn."""
        instructions, input_items = _to_responses_input(messages)
        request_kwargs: dict[str, Any] = {
            "model": self._model,
            "input": input_items,
        }

        if instructions:
            request_kwargs["instructions"] = instructions

        if self._reasoning_effort != "none":
            request_kwargs["reasoning"] = {"effort": self._reasoning_effort}

        if tools:
            request_kwargs["tools"] = [_to_responses_tool(t) for t in tools]
            request_kwargs["parallel_tool_calls"] = self._parallel_tool_calls

        response = await self._client.responses.create(**request_kwargs)

        text_parts: list[str] = []
        parsed_calls: list[ToolCallRequest] = []

        for item in response.output:
            item_type = getattr(item, "type", None)

            if item_type == "function_call":
                raw_args = getattr(item, "arguments", None) or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError as exc:
                    raise ToolExecutionError(
                        f"Model emitted invalid JSON arguments for {item.name}: {raw_args}"
                    ) from exc

                if not isinstance(args, dict):
                    raise ToolExecutionError(
                        f"Expected JSON object for {item.name} arguments, got {type(args).__name__}"
                    )

                parsed_calls.append(
                    ToolCallRequest(
                        call_id=item.call_id,
                        tool_name=item.name,
                        arguments=args,
                    )
                )
            elif item_type == "message":
                for content_part in getattr(item, "content", []) or []:
                    if getattr(content_part, "type", None) == "output_text":
                        text_parts.append(content_part.text)

        content = "\n".join(text_parts) if text_parts else None
        return ModelTurn(content=content, tool_calls=parsed_calls)


def _to_responses_tool(tool: ToolDefinition) -> dict[str, Any]:
    """Convert a transport-agnostic ToolDefinition into Responses API flat tool schema."""
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
    }


def _to_responses_input(
    messages: Sequence[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Split system prompts into `instructions` and translate history into `input` items."""
    system_parts: list[str] = []
    items: list[dict[str, Any]] = []

    for msg in messages:
        role = msg["role"]

        if role == "system":
            if msg.get("content"):
                system_parts.append(msg["content"])
            continue

        if role == "assistant" and msg.get("tool_calls"):
            if msg.get("content"):
                items.append({"role": "assistant", "content": msg["content"]})
            for tc in msg["tool_calls"]:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tc["call_id"],
                        "name": tc["tool_name"],
                        "arguments": json.dumps(tc.get("arguments", {})),
                    }
                )
            continue

        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg["tool_call_id"],
                    "output": msg["content"],
                }
            )
            continue

        items.append({"role": role, "content": msg.get("content", "")})

    instructions = "\n\n".join(system_parts) if system_parts else None
    return instructions, items
