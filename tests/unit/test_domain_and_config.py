"""unit tests verifying domain invariants, fail-closed risk mapping, and config safety."""

import pytest
from pydantic import ValidationError

from autonomous_support_agent.config import AppSettings
from autonomous_support_agent.domain import (
    RETAIL_TOOL_RISK_REGISTRY,
    ToolCallRequest,
    ToolRiskClass,
    get_tool_risk,
)


def test_retail_tool_registry_completeness() -> None:
    """All 15 tau2-bench Retail tools must be explicitly classified."""
    assert len(RETAIL_TOOL_RISK_REGISTRY) == 15
    read_only = [k for k, v in RETAIL_TOOL_RISK_REGISTRY.items() if v == ToolRiskClass.READ_ONLY]
    control = [k for k, v in RETAIL_TOOL_RISK_REGISTRY.items() if v == ToolRiskClass.CONTROL]
    writes = [
        k for k, v in RETAIL_TOOL_RISK_REGISTRY.items() if v == ToolRiskClass.IRREVERSIBLE_WRITE
    ]
    assert len(read_only) == 6
    assert len(control) == 2
    assert len(writes) == 7


def test_unknown_tool_fails_closed_to_irreversible() -> None:
    """Any unregistered tool must default to IRREVERSIBLE_WRITE so it cannot bypass HITL."""
    assert get_tool_risk("delete_entire_database") == ToolRiskClass.IRREVERSIBLE_WRITE


def test_tool_call_request_is_strict_and_immutable() -> None:
    req = ToolCallRequest(
        call_id="call_1",
        tool_name="cancel_pending_order",
        arguments={"order_id": "#W12345", "reason": "no longer needed"},
    )
    assert req.risk_class == ToolRiskClass.IRREVERSIBLE_WRITE

    # Immutability check
    with pytest.raises(ValidationError):
        req.tool_name = "get_order_details"  # ty: ignore[invalid-assignment]

    # Extra field rejection check
    with pytest.raises(ValidationError):
        ToolCallRequest(
            call_id="call_2",
            tool_name="get_order_details",
            unexpected_field="boom",  # ty: ignore[unknown-argument]
        )


def test_settings_default_safe_for_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings must instantiate without API keys and mask secrets when provided."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = AppSettings(_env_file=None)  # type: ignore[call-arg]
    assert settings.llm_model == "gpt-6-luna"
    assert settings.openai_api_key is None

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-12345")
    settings_with_key = AppSettings(_env_file=None)  # type: ignore[call-arg]
    assert "sk-test-secret-12345" not in repr(settings_with_key)
