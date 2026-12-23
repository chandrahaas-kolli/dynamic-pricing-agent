"""Runtime configuration read from the environment (.env in development), with
non-secret defaults so importing this module never requires a .env file.

Settings is validated once, at startup, via the cached get_settings(): a bad
value stops the app with a ValidationError naming every bad field, instead of
failing later wherever that setting happens to be used. Extra .env keys that
aren't declared here (e.g. AWS_PROFILE, read directly by boto3) are ignored
rather than rejected.
"""

import os
from functools import lru_cache
from typing import Literal, NamedTuple

from botocore.config import Config
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Declares every setting this app reads, with its default and validation."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    # Which provider builds the LLM clients in src/agent.py; see
    # active_llm_config. Bedrock stays available via LLM_PROVIDER=bedrock.
    llm_provider: Literal["bedrock", "anthropic"] = Field(default="anthropic")
    bedrock_region: str = Field(default="us-east-1", pattern=r"^[a-z]{2}(-[a-z]+)+-\d$")
    bedrock_model_id: str = Field(
        default="global.anthropic.claude-sonnet-4-6", min_length=1
    )
    staging_db_path: str = Field(default="data/staging.db", min_length=1)
    bedrock_connect_timeout: float = Field(default=5, gt=0, le=60)
    bedrock_read_timeout: float = Field(default=60, gt=0, le=120)
    bedrock_max_tokens: int = Field(default=1024, ge=1, le=4096)
    # Bedrock on-demand list price for the global cross-region profile, in USD
    # per 1M tokens; used only for estimated cost, not billing truth.
    bedrock_input_price_per_mtok: float = Field(default=3.00, gt=0)
    bedrock_output_price_per_mtok: float = Field(default=15.00, gt=0)
    # Anthropic's own API, used only when llm_provider == "anthropic". Absent
    # or empty (the default) means no client can be built for it; the
    # factories in src/agent.py raise a clear error at build time, not here,
    # since Settings validates at startup regardless of which provider a
    # later run actually selects.
    anthropic_api_key: SecretStr | None = Field(default=None)
    anthropic_model_id: str = Field(default="claude-sonnet-5-5", min_length=1)
    # Anthropic first-party list price, in USD per 1M tokens; used only for
    # estimated cost, not billing truth.
    anthropic_input_price_per_mtok: float = Field(default=2.00, gt=0)
    anthropic_output_price_per_mtok: float = Field(default=10.00, gt=0)
    # Optional: tracing is on only when both keys are present and non-empty;
    # absent or empty (the default) means tracing is off and no Langfuse
    # client is ever created. langfuse_secret_key is a SecretStr so it never
    # appears in a repr, log line or error message.
    langfuse_public_key: str | None = Field(default=None)
    langfuse_secret_key: SecretStr | None = Field(default=None)
    langfuse_base_url: str = Field(
        default="https://us.cloud.langfuse.com", min_length=1
    )
    # Passed to Langfuse as the trace environment (see src/tracing.py).
    app_env: Literal["dev", "prod"] = Field(default="dev")
    # Per-run LLM spend cap (see src/agent.py's run_budget_exhausted);
    # estimated cost, not billing truth.
    max_run_cost_usd: float = Field(default=1.0, gt=0)

    @field_validator("staging_db_path")
    @classmethod
    def folder_must_exist(cls, value):
        """Reject a path whose folder doesn't exist; a bare file name means the current folder."""
        directory = os.path.dirname(value) or "."
        if not os.path.isdir(directory):
            raise ValueError(
                f"Invalid staging_db_path {value!r}: folder {directory!r} does not exist"
            )

        return value


@lru_cache(maxsize=1)
def get_settings():
    """Return the cached Settings, built (and validated) on first call.

    Cached so the app reads and validates the environment once. Call
    get_settings.cache_clear() to force a re-read; tests do this
    automatically (see conftest.py).
    """
    return Settings()


class ActiveLLM(NamedTuple):
    """The provider, model_id and per-token prices currently selected by
    Settings.llm_provider -- one object, so a caller can never pair one
    provider's model with another provider's price.
    """

    provider: str
    model_id: str
    input_price_per_mtok: float
    output_price_per_mtok: float


def active_llm_config() -> ActiveLLM:
    """Return the ActiveLLM for whichever provider Settings.llm_provider selects."""
    settings = get_settings()
    if settings.llm_provider == "anthropic":
        return ActiveLLM(
            "anthropic",
            settings.anthropic_model_id,
            settings.anthropic_input_price_per_mtok,
            settings.anthropic_output_price_per_mtok,
        )
    return ActiveLLM(
        "bedrock",
        settings.bedrock_model_id,
        settings.bedrock_input_price_per_mtok,
        settings.bedrock_output_price_per_mtok,
    )


def bedrock_client_config() -> Config:
    """Return the botocore Config shared by every Bedrock client.

    Retries are hard-coded to 1 total attempt (never a setting): our own
    MAX_ATTEMPTS loop in agent.py's invoke_with_retries is the only retry
    layer. If botocore retried underneath it too, the two would stack and
    a single observation could make MAX_ATTEMPTS x botocore's own retry
    count real requests instead of MAX_ATTEMPTS.
    """
    settings = get_settings()
    return Config(
        retries={"total_max_attempts": 1},
        connect_timeout=settings.bedrock_connect_timeout,
        read_timeout=settings.bedrock_read_timeout,
    )
