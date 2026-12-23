import re

import pydantic
import pytest

from src.config import (
    ActiveLLM,
    Settings,
    active_llm_config,
    bedrock_client_config,
    get_settings,
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    # Settings reads the developer's real .env and shell env by default;
    # strip anything that could leak into these tests.
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("BEDROCK_REGION", raising=False)
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)
    monkeypatch.delenv("STAGING_DB_PATH", raising=False)
    monkeypatch.delenv("BEDROCK_CONNECT_TIMEOUT", raising=False)
    monkeypatch.delenv("BEDROCK_READ_TIMEOUT", raising=False)
    monkeypatch.delenv("BEDROCK_MAX_TOKENS", raising=False)
    monkeypatch.delenv("BEDROCK_INPUT_PRICE_PER_MTOK", raising=False)
    monkeypatch.delenv("BEDROCK_OUTPUT_PRICE_PER_MTOK", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_MODEL_ID", raising=False)
    monkeypatch.delenv("ANTHROPIC_INPUT_PRICE_PER_MTOK", raising=False)
    monkeypatch.delenv("ANTHROPIC_OUTPUT_PRICE_PER_MTOK", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("MAX_RUN_COST_USD", raising=False)


def test_defaults_load():
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "anthropic"
    assert settings.bedrock_region == "us-east-1"
    assert settings.bedrock_model_id == "global.anthropic.claude-sonnet-4-6"
    assert settings.staging_db_path == "data/staging.db"
    assert settings.bedrock_connect_timeout == 5
    assert settings.bedrock_read_timeout == 60
    assert settings.bedrock_max_tokens == 1024
    assert settings.bedrock_input_price_per_mtok == 3.00
    assert settings.bedrock_output_price_per_mtok == 15.00
    assert settings.anthropic_api_key is None
    assert settings.anthropic_model_id == "claude-sonnet-5-5"
    assert settings.anthropic_input_price_per_mtok == 2.00
    assert settings.anthropic_output_price_per_mtok == 10.00
    assert settings.langfuse_public_key is None
    assert settings.langfuse_secret_key is None
    assert settings.langfuse_base_url == "https://us.cloud.langfuse.com"
    assert settings.app_env == "dev"
    assert settings.max_run_cost_usd == 1.0


def test_invalid_bedrock_region_raises(monkeypatch):
    monkeypatch.setenv("BEDROCK_REGION", "us-eats1")
    with pytest.raises(pydantic.ValidationError):
        Settings(_env_file=None)


def test_empty_bedrock_model_id_raises(monkeypatch):
    monkeypatch.setenv("BEDROCK_MODEL_ID", "")
    with pytest.raises(pydantic.ValidationError):
        Settings(_env_file=None)


def test_staging_db_path_missing_folder_raises(tmp_path, monkeypatch):
    missing_dir = tmp_path / "missing"
    db_path = str(missing_dir / "staging.db")
    monkeypatch.setenv("STAGING_DB_PATH", db_path)

    with pytest.raises(pydantic.ValidationError, match=re.escape(str(missing_dir))):
        Settings(_env_file=None)


def test_staging_db_path_bare_filename_is_valid(monkeypatch):
    monkeypatch.setenv("STAGING_DB_PATH", "staging.db")
    settings = Settings(_env_file=None)
    assert settings.staging_db_path == "staging.db"


def test_staging_db_path_inside_existing_folder_is_valid(tmp_path, monkeypatch):
    db_path = str(tmp_path / "staging.db")
    monkeypatch.setenv("STAGING_DB_PATH", db_path)
    settings = Settings(_env_file=None)
    assert settings.staging_db_path == db_path


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("BEDROCK_REGION", "eu-west-1")
    settings = Settings(_env_file=None)
    assert settings.bedrock_region == "eu-west-1"


@pytest.mark.parametrize(
    ("env_var", "value", "expected"),
    [
        ("BEDROCK_CONNECT_TIMEOUT", "10", 10.0),
        ("BEDROCK_READ_TIMEOUT", "30", 30.0),
        ("BEDROCK_MAX_TOKENS", "2048", 2048),
    ],
)
def test_bedrock_timeout_and_max_tokens_env_overrides(
    monkeypatch, env_var, value, expected
):
    monkeypatch.setenv(env_var, value)
    settings = Settings(_env_file=None)
    assert getattr(settings, env_var.lower()) == expected


@pytest.mark.parametrize(
    ("env_var", "value"),
    [
        ("BEDROCK_CONNECT_TIMEOUT", "0"),
        ("BEDROCK_CONNECT_TIMEOUT", "-1"),
        ("BEDROCK_CONNECT_TIMEOUT", "60.1"),
        ("BEDROCK_READ_TIMEOUT", "0"),
        ("BEDROCK_READ_TIMEOUT", "-1"),
        ("BEDROCK_READ_TIMEOUT", "120.1"),
        ("BEDROCK_MAX_TOKENS", "0"),
        ("BEDROCK_MAX_TOKENS", "-1"),
        ("BEDROCK_MAX_TOKENS", "4097"),
    ],
)
def test_bedrock_timeout_and_max_tokens_reject_out_of_range(
    monkeypatch, env_var, value
):
    monkeypatch.setenv(env_var, value)
    with pytest.raises(pydantic.ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("env_var", "value", "expected"),
    [
        ("BEDROCK_INPUT_PRICE_PER_MTOK", "5.5", 5.5),
        ("BEDROCK_OUTPUT_PRICE_PER_MTOK", "20", 20.0),
    ],
)
def test_bedrock_price_env_overrides(monkeypatch, env_var, value, expected):
    monkeypatch.setenv(env_var, value)
    settings = Settings(_env_file=None)
    assert getattr(settings, env_var.lower()) == expected


@pytest.mark.parametrize(
    ("env_var", "value"),
    [
        ("BEDROCK_INPUT_PRICE_PER_MTOK", "0"),
        ("BEDROCK_INPUT_PRICE_PER_MTOK", "-1"),
        ("BEDROCK_OUTPUT_PRICE_PER_MTOK", "0"),
        ("BEDROCK_OUTPUT_PRICE_PER_MTOK", "-1"),
    ],
)
def test_bedrock_price_rejects_zero_and_negative(monkeypatch, env_var, value):
    monkeypatch.setenv(env_var, value)
    with pytest.raises(pydantic.ValidationError):
        Settings(_env_file=None)


def test_bedrock_client_config_has_single_attempt_and_configured_timeouts(monkeypatch):
    monkeypatch.setenv("BEDROCK_CONNECT_TIMEOUT", "7")
    monkeypatch.setenv("BEDROCK_READ_TIMEOUT", "42")

    config = bedrock_client_config()

    assert config.retries == {"total_max_attempts": 1}
    assert config.connect_timeout == get_settings().bedrock_connect_timeout == 7
    assert config.read_timeout == get_settings().bedrock_read_timeout == 42


def test_langfuse_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-real")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-real")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://custom.langfuse.example")

    settings = Settings(_env_file=None)

    assert settings.langfuse_public_key == "pk-real"
    assert settings.langfuse_secret_key.get_secret_value() == "sk-real"
    assert settings.langfuse_base_url == "https://custom.langfuse.example"


def test_langfuse_secret_key_never_appears_in_repr(monkeypatch):
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-super-secret")
    settings = Settings(_env_file=None)

    assert "sk-super-secret" not in repr(settings)
    assert "sk-super-secret" not in repr(settings.langfuse_secret_key)
    assert "sk-super-secret" not in str(settings.langfuse_secret_key)


def test_app_env_accepts_prod(monkeypatch):
    monkeypatch.setenv("APP_ENV", "prod")
    settings = Settings(_env_file=None)
    assert settings.app_env == "prod"


def test_app_env_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv("APP_ENV", "staging")
    with pytest.raises(pydantic.ValidationError):
        Settings(_env_file=None)


def test_max_run_cost_usd_env_override(monkeypatch):
    monkeypatch.setenv("MAX_RUN_COST_USD", "5.5")
    settings = Settings(_env_file=None)
    assert settings.max_run_cost_usd == 5.5


@pytest.mark.parametrize("value", ["0", "-1"])
def test_max_run_cost_usd_rejects_zero_and_negative(monkeypatch, value):
    monkeypatch.setenv("MAX_RUN_COST_USD", value)
    with pytest.raises(pydantic.ValidationError):
        Settings(_env_file=None)


def test_llm_provider_accepts_bedrock(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "bedrock"


def test_llm_provider_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(pydantic.ValidationError):
        Settings(_env_file=None)


def test_anthropic_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-real")
    monkeypatch.setenv("ANTHROPIC_MODEL_ID", "claude-custom")
    monkeypatch.setenv("ANTHROPIC_INPUT_PRICE_PER_MTOK", "4.0")
    monkeypatch.setenv("ANTHROPIC_OUTPUT_PRICE_PER_MTOK", "20.0")

    settings = Settings(_env_file=None)

    assert settings.anthropic_api_key.get_secret_value() == "sk-real"
    assert settings.anthropic_model_id == "claude-custom"
    assert settings.anthropic_input_price_per_mtok == 4.0
    assert settings.anthropic_output_price_per_mtok == 20.0


@pytest.mark.parametrize(
    "env_var",
    ["ANTHROPIC_INPUT_PRICE_PER_MTOK", "ANTHROPIC_OUTPUT_PRICE_PER_MTOK"],
)
@pytest.mark.parametrize("value", ["0", "-1"])
def test_anthropic_price_rejects_zero_and_negative(monkeypatch, env_var, value):
    monkeypatch.setenv(env_var, value)
    with pytest.raises(pydantic.ValidationError):
        Settings(_env_file=None)


def test_anthropic_api_key_never_appears_in_repr(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-super-secret")
    settings = Settings(_env_file=None)

    assert "sk-super-secret" not in repr(settings)
    assert "sk-super-secret" not in repr(settings.anthropic_api_key)
    assert "sk-super-secret" not in str(settings.anthropic_api_key)


def test_active_llm_config_defaults_to_anthropic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_MODEL_ID", "claude-custom")
    monkeypatch.setenv("ANTHROPIC_INPUT_PRICE_PER_MTOK", "4.0")
    monkeypatch.setenv("ANTHROPIC_OUTPUT_PRICE_PER_MTOK", "20.0")
    get_settings.cache_clear()

    assert active_llm_config() == ActiveLLM("anthropic", "claude-custom", 4.0, 20.0)


def test_active_llm_config_bedrock_when_selected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "bedrock-custom")
    monkeypatch.setenv("BEDROCK_INPUT_PRICE_PER_MTOK", "1.0")
    monkeypatch.setenv("BEDROCK_OUTPUT_PRICE_PER_MTOK", "5.0")
    get_settings.cache_clear()

    assert active_llm_config() == ActiveLLM("bedrock", "bedrock-custom", 1.0, 5.0)
