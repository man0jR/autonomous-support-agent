"""Unit tests for OpenAILLMClient Responses API wire translation and error handling."""

from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_support_agent.adapters.llm import OpenAILLMClient
from autonomous_support_agent.config import AppSettings
from autonomous_support_agent.domain import ConfigurationError, ToolExecutionError
from autonomous_support_agent.ports import ToolDefinition


class FakeResponses:
    """Captures outgoing kwargs and returns a pre-canned Responses API object."""

    def __init__(self, output: list[Any]) -> None:
        self._response = SimpleNamespace(output=output)
        self.last_kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.last_kwargs = kwargs
        return self._response


def _fake_client(output: list[Any]) -> tuple[Any, FakeResponses]:
    responses = FakeResponses(output)
    client = SimpleNamespace(responses=responses)
    return client, responses


def test_missing_api_key_raises_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = AppSettings(_env_file=None)  # type: ignore[call-arg]

    with pytest.raises(ConfigurationError):
        OpenAILLMClient(settings)


@pytest.mark.asyncio
async def test_generate_text_reply_and_forwards_reasoning_effort() -> None:
    settings = AppSettings(llm_model="gpt-6-luna", llm_reasoning_effort="low")
    msg_item = SimpleNamespace(
        type="message",
        content=[SimpleNamespace(type="output_text", text="Your order is pending.")],
    )
    fake_sdk, responses = _fake_client([msg_item])
    adapter = OpenAILLMClient(settings, client=fake_sdk)

    turn = await adapter.generate(
        messages=[
            {"role": "system", "content": "Follow policy."},
            {"role": "user", "content": "Status?"},
        ],
        tools=[],
    )

    assert turn.content == "Your order is pending."
    assert turn.tool_calls == []
    assert responses.last_kwargs["model"] == "gpt-6-luna"
    assert responses.last_kwargs["instructions"] == "Follow policy."
    assert responses.last_kwargs["reasoning"] == {"effort": "low"}
    assert "tools" not in responses.last_kwargs


@pytest.mark.asyncio
async def test_generate_parses_tool_calls_and_translates_history() -> None:
    settings = AppSettings(llm_reasoning_effort="medium")
    call_item = SimpleNamespace(
        type="function_call",
        call_id="call_abc",
        name="get_order_details",
        arguments='{"order_id": "#W100"}',
    )
    fake_sdk, responses = _fake_client([call_item])
    adapter = OpenAILLMClient(settings, client=fake_sdk)

    history = [
        {"role": "user", "content": "Check #W100"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "call_id": "call_0",
                    "tool_name": "get_order_details",
                    "arguments": {"order_id": "#W100"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "name": "get_order_details",
            "content": "{}",
            "ok": True,
        },
    ]
    tools = [
        ToolDefinition(
            name="get_order_details",
            description="Fetch order details",
            parameters={"type": "object", "properties": {"order_id": {"type": "string"}}},
        )
    ]

    turn = await adapter.generate(messages=history, tools=tools)

    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].call_id == "call_abc"
    assert turn.tool_calls[0].arguments == {"order_id": "#W100"}
    assert responses.last_kwargs["parallel_tool_calls"] is True
    # Verify history items use Responses API function_call / function_call_output format
    assert responses.last_kwargs["input"][1]["type"] == "function_call"
    assert responses.last_kwargs["input"][2] == {
        "type": "function_call_output",
        "call_id": "call_0",
        "output": "{}",
    }


@pytest.mark.asyncio
async def test_malformed_tool_json_raises_tool_execution_error() -> None:
    settings = AppSettings()
    bad_call = SimpleNamespace(
        type="function_call",
        call_id="call_bad",
        name="get_order_details",
        arguments="{not valid json",
    )
    fake_sdk, _ = _fake_client([bad_call])
    adapter = OpenAILLMClient(settings, client=fake_sdk)

    with pytest.raises(ToolExecutionError, match="invalid JSON arguments"):
        await adapter.generate(messages=[{"role": "user", "content": "Hi"}], tools=[])
