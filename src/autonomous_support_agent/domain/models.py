"""Pure domain models for tool calls, risk classification, guardrails, and HITL approvals.

Zero framework imports allowed in this module.
"""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ToolRiskClass(StrEnum):
    """Risk tier governing whether a tool can auto-execute or requires HITL sign-off."""

    READ_ONLY = "read_only"
    CONTROL = "control"
    IRREVERSIBLE_WRITE = "irreversible_write"


# Explicit classification of all 15 tau2-bench Retail tools.
# Keeping this as a pure domain constant lets both the guardrail node (Level 3)
# and the eval metrics calculator (Level 1 M3) share a single source of truth.
RETAIL_TOOL_RISK_REGISTRY: dict[str, ToolRiskClass] = {
    # Read-only lookups (6)
    "find_user_id_by_email": ToolRiskClass.READ_ONLY,
    "find_user_id_by_name_zip": ToolRiskClass.READ_ONLY,
    "get_user_details": ToolRiskClass.READ_ONLY,
    "get_order_details": ToolRiskClass.READ_ONLY,
    "get_product_details": ToolRiskClass.READ_ONLY,
    "list_all_product_types": ToolRiskClass.READ_ONLY,
    # Utility & conversation control (2)
    "calculate": ToolRiskClass.CONTROL,
    "transfer_to_human_agents": ToolRiskClass.CONTROL,
    # State-mutating / irreversible writes (7)
    "cancel_pending_order": ToolRiskClass.IRREVERSIBLE_WRITE,
    "modify_pending_order_address": ToolRiskClass.IRREVERSIBLE_WRITE,
    "modify_pending_order_items": ToolRiskClass.IRREVERSIBLE_WRITE,
    "modify_pending_order_payment": ToolRiskClass.IRREVERSIBLE_WRITE,
    "modify_user_address": ToolRiskClass.IRREVERSIBLE_WRITE,
    "return_delivered_order_items": ToolRiskClass.IRREVERSIBLE_WRITE,
    "exchange_delivered_order_items": ToolRiskClass.IRREVERSIBLE_WRITE,
}


def get_tool_risk(tool_name: str) -> ToolRiskClass:
    """Resolve a tool's risk tier, failing closed for any unregistered tool.

    Edge case: If a new mutating tool is added upstream or a name is misspelled,
    defaulting to IRREVERSIBLE_WRITE guarantees it cannot silently bypass HITL.
    """
    return RETAIL_TOOL_RISK_REGISTRY.get(tool_name, ToolRiskClass.IRREVERSIBLE_WRITE)


class ToolCallRequest(BaseModel):
    """Normalized request to invoke a single domain tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)

    @property
    def risk_class(self) -> ToolRiskClass:
        return get_tool_risk(self.tool_name)


class ToolCallResult(BaseModel):
    """Normalized outcome of executing a tool call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    ok: bool
    output: str
    error_code: str | None = None


class GuardrailStatus(StrEnum):
    """Deterministic pre-execution decision emitted by the guardrail node."""

    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


class GuardrailVerdict(BaseModel):
    """Structured audit record for why a tool call was allowed, paused, or denied."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: GuardrailStatus
    reason: str = Field(min_length=1)
    rule_id: str | None = None


class ApprovalStatus(StrEnum):
    """Human (or eval policy) sign-off outcome for an irreversible action."""

    APPROVED = "approved"
    REJECTED = "rejected"


class ApprovalDecision(BaseModel):
    """Idempotent human sign-off payload used to resume a paused LangGraph interrupt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Prevents double-execution (e.g., double refunds) on HTTP retries or double-clicks
    idempotency_key: str = Field(min_length=1)
    call_id: str = Field(min_length=1)
    status: ApprovalStatus
    reviewer: str = Field(min_length=1)
    reason: str | None = None
    decided_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
