"""Typed, environment-driven application settings.

Why Pydantic BaseSettings:
- Validates config at startup (fail-fast) rather than crashing mid-conversation.
- Keeps vendor/model knobs (like gpt-6-luna reasoning_effort) declarative so
  single-variable eval experiments only change env vars, never code.
"""

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Core runtime settings for the autonomous support agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore unrelated OS env vars on Windows
    )

    app_env: Literal["local", "eval", "prod"] = "local"

    # Swappable LLM configuration (provider adapter reads these in Level 1 M2)
    llm_provider: Literal["openai"] = "openai"
    llm_model: str = "gpt-6-luna"
    llm_reasoning_effort: Literal["none", "low", "medium", "high"] = "medium"

    # Optional at load time so unit tests run without API credentials;
    # SecretStr prevents accidental leakage in repr() / tracebacks / logs.
    openai_api_key: SecretStr | None = None

    # Hard upper bound on ReAct iterations to prevent degenerate tool loops
    max_agent_steps: int = Field(default=15, ge=1, le=50)

    llm_parallel_tool_calls: bool = True
