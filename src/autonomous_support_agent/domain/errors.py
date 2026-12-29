"""Domain-specific exception hierarchy.

Why custom exceptions here:
- Lets orchestration and API layers distinguish retryable tool failures from
  hard policy/guardrail violations without catching raw vendor SDK exceptions.
"""


class SupportAgentError(Exception):
    """Base error for all domain and orchestration failures."""


class ConfigurationError(SupportAgentError):
    """Raised when required runtime configuration (e.g., API key) is missing."""


class ToolExecutionError(SupportAgentError):
    """Raised when a tool call fails due to invalid arguments or runtime error."""


class GuardrailViolationError(SupportAgentError):
    """Raised when a deterministic policy guardrail blocks an action."""
