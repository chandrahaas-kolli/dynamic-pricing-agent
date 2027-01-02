import asyncio
import http.server
import json
import os
import sqlite3
import threading
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TypedDict

import anthropic
import httpx2
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError
from langchain_anthropic import ChatAnthropic
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, StateGraph

from src import staging
from src.agent import (
    ANTHROPIC_RETRYABLE_EXCEPTIONS,
    GRAPH_RECURSION_LIMIT,
    MAX_ATTEMPTS,
    _build_chat_model,
    _cap_brief,
    _llm_call_rows,
    _market_brief,
    _usage_writer,
    analyze_position_node,
    app,
    apply_dominance_clamp_node,
    build_competitors_text,
    build_market_move_text,
    check_move_size_node,
    competitor_move_check_node,
    compute_step_node,
    describe_target,
    enforce_bounds_node,
    escalate_node,
    gate_node,
    get_cap_brief_llm,
    get_connection,
    get_market_brief_llm,
    get_step_llm,
    invoke_with_retries,
    llm_step_size_node,
    no_action_node,
    pair_competitors_node,
    persist_node,
    reason_node,
    resolve_target_price_node,
    route_check_move_size,
    route_comp_move_check,
    route_gate,
    route_llm_step_size,
    run_budget_exhausted,
    validate_input_node,
)
from src.config import active_llm_config, get_settings
from src.llm_schemas import CapExceededBrief, MarketMoveBrief, StepDecision
from src.logs import configure_logging
from src.pricing import (
    canonical_timestamp,
    observation_fingerprint,
    validate_observed_at,
)
from src.prompts import STEP_SIZE_SYSTEM_PROMPT


def _client_error(code, message="failure"):
    return ClientError({"Error": {"Code": code, "Message": message}}, "Converse")


class _FakeStepLLM:
    """Stand-in for get_step_llm()'s return value: records the messages it
    was invoked with and returns a preset with_structured_output-style dict.

    Pass a single dict/result to return it on every call, or a list to pop
    one outcome per call (an outcome that's an Exception instance is raised
    instead of returned) — mirrors Mock's side_effect for a sequence of
    retry attempts.
    """

    def __init__(self, result):
        if isinstance(result, list):
            self._side_effects = iter(result)
            self._result = None
        else:
            self._side_effects = None
            self._result = result
        self.messages = None
        self.call_count = 0

    async def ainvoke(self, messages):
        self.messages = messages
        self.call_count += 1
        if self._side_effects is not None:
            outcome = next(self._side_effects)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return self._result


def _raw(input_tokens=None, output_tokens=None, request_id=None):
    """A stand-in for result["raw"] (the underlying AIMessage) carrying just
    enough usage_metadata/response_metadata for invoke_with_retries to read.
    """
    usage_metadata = None
    if input_tokens is not None or output_tokens is not None:
        usage_metadata = {"input_tokens": input_tokens, "output_tokens": output_tokens}
    response_metadata = {}
    if request_id is not None:
        response_metadata = {"ResponseMetadata": {"RequestId": request_id}}
    return SimpleNamespace(
        usage_metadata=usage_metadata, response_metadata=response_metadata
    )


# --- invoke_with_retries / llm_usage ---
def test_invoke_with_retries_ok_attempt_records_tokens_and_request_id():
    fake = _FakeStepLLM(
        {
            "parsed": StepDecision(step_pct=0.02, rationale="x"),
            "parsing_error": None,
            "raw": _raw(input_tokens=120, output_tokens=40, request_id="req-1"),
        }
    )
    parsed, errors, attempts, usage = asyncio.run(invoke_with_retries(fake, []))
    assert parsed is not None
    assert usage == [
        {
            "attempt": 1,
            "input_tokens": 120,
            "output_tokens": 40,
            "request_id": "req-1",
            "outcome": "ok",
        }
    ]


def test_invoke_with_retries_invalid_output_attempt_records_tokens_and_request_id(
    monkeypatch,
):
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    fake = _FakeStepLLM(
        {
            "parsed": None,
            "parsing_error": ValueError("bad output"),
            "raw": _raw(input_tokens=80, output_tokens=5, request_id="req-2"),
        }
    )
    _, _, _, usage = asyncio.run(invoke_with_retries(fake, []))
    assert usage[0] == {
        "attempt": 1,
        "input_tokens": 80,
        "output_tokens": 5,
        "request_id": "req-2",
        "outcome": "invalid_output",
    }


def test_invoke_with_retries_missing_raw_gives_none_tokens_never_zero(monkeypatch):
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    fake = _FakeStepLLM({"parsed": None, "parsing_error": None, "raw": None})
    _, _, _, usage = asyncio.run(invoke_with_retries(fake, []))
    assert usage[0]["input_tokens"] is None
    assert usage[0]["output_tokens"] is None
    assert usage[0]["request_id"] is None


def test_invoke_with_retries_raw_with_no_usage_metadata_gives_none_tokens(monkeypatch):
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    fake = _FakeStepLLM({"parsed": None, "parsing_error": None, "raw": _raw()})
    _, _, _, usage = asyncio.run(invoke_with_retries(fake, []))
    assert usage[0]["input_tokens"] is None
    assert usage[0]["output_tokens"] is None
    assert usage[0]["request_id"] is None


def test_invoke_with_retries_throttled_attempts_produce_no_usage_record():
    fake = _FakeStepLLM([_client_error("ThrottlingException")] * 3)
    _, errors, attempts, usage = asyncio.run(invoke_with_retries(fake, []))
    assert attempts == 3
    assert usage == []


def test_invoke_with_retries_mixed_run_records_only_answered_attempts():
    fake = _FakeStepLLM(
        [
            {
                "parsed": None,
                "parsing_error": None,
                "raw": _raw(input_tokens=10, output_tokens=1, request_id="req-a"),
            },
            _client_error("ThrottlingException"),
            {
                "parsed": StepDecision(step_pct=0.02, rationale="x"),
                "parsing_error": None,
                "raw": _raw(input_tokens=15, output_tokens=3, request_id="req-c"),
            },
        ]
    )
    parsed, errors, attempts, usage = asyncio.run(invoke_with_retries(fake, []))
    assert parsed is not None
    assert attempts == 3
    assert [record["attempt"] for record in usage] == [1, 3]
    assert usage[0]["outcome"] == "invalid_output"
    assert usage[1]["outcome"] == "ok"


def test_invoke_with_retries_logs_llm_retry_before_each_backoff_sleep(
    monkeypatch, capsys
):
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    configure_logging()
    fake = _FakeStepLLM([_client_error("ThrottlingException", "do not log this")] * 3)

    asyncio.run(invoke_with_retries(fake, []))

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    retries = [line for line in lines if line["event"] == "llm_retry"]
    assert [retry["attempt"] for retry in retries] == [1, 2]
    assert all(retry["level"] == "WARNING" for retry in retries)
    assert all(retry["error_code"] == "ThrottlingException" for retry in retries)


def test_invoke_with_retries_logs_llm_failed_with_codes_only_on_exhaustion(
    monkeypatch, capsys
):
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    configure_logging()
    fake = _FakeStepLLM([_client_error("ThrottlingException", "do not log this")] * 3)

    asyncio.run(invoke_with_retries(fake, []))

    out = capsys.readouterr().out
    lines = [json.loads(line) for line in out.splitlines()]
    failed = next(line for line in lines if line["event"] == "llm_failed")
    assert failed["level"] == "ERROR"
    assert failed["attempts"] == 3
    assert failed["error_codes"] == ["ThrottlingException"] * 3
    assert "do not log this" not in out


def test_invoke_with_retries_logs_llm_failed_immediately_on_non_retryable_error(
    capsys,
):
    configure_logging()
    fake = _FakeStepLLM([_client_error("AccessDeniedException", "do not log this")])

    asyncio.run(invoke_with_retries(fake, []))

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["event"] for line in lines] == ["llm_failed"]
    assert lines[0]["error_codes"] == ["AccessDeniedException"]


def test_invoke_with_retries_direct_call_without_ids_logs_none_for_both(
    monkeypatch, capsys
):
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    configure_logging()
    fake = _FakeStepLLM([_client_error("ThrottlingException")] * 3)

    asyncio.run(invoke_with_retries(fake, []))  # no run_id/product_id passed

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines  # llm_retry x2 + llm_failed
    assert all(line["run_id"] is None for line in lines)
    assert all(line["product_id"] is None for line in lines)


class _FlakyOnceLLM:
    """Async stand-in for a structured LLM: the first call returns no parsed
    answer, which forces one retry, and every later call succeeds.
    """

    def __init__(self):
        self.call_count = 0

    async def ainvoke(self, messages):
        self.call_count += 1
        if self.call_count == 1:
            return {"parsed": None, "parsing_error": None, "raw": None}
        return {
            "parsed": StepDecision(step_pct=0.02, rationale="x"),
            "parsing_error": None,
            "raw": None,
        }


def test_invoke_with_retries_backoff_does_not_block_other_products(monkeypatch):
    # Each product waits 0.2s once. Waiting together takes about 0.2s in
    # total; a blocking sleep would make them queue, about 1.0s.
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0.2, 0.2))
    fakes = [_FlakyOnceLLM() for _ in range(5)]

    async def _run_all():
        return await asyncio.gather(*(invoke_with_retries(fake, []) for fake in fakes))

    start = time.perf_counter()
    results = asyncio.run(_run_all())
    elapsed = time.perf_counter() - start

    for parsed, errors, attempts, _ in results:
        assert parsed is not None
        assert errors == ["invalid output: no structured answer"]
        assert attempts == 2
    assert [fake.call_count for fake in fakes] == [2] * 5
    assert elapsed < 0.6


# escalate_node now calls _cap_brief/_market_brief whenever needs_brief is
# True, which would otherwise call Bedrock for real. Autouse so every test
# in this file gets a default success, not just the ones that mention it.
@pytest.fixture(autouse=True)
def _mock_brief_llms(monkeypatch):
    cap_fake = _FakeStepLLM(
        {
            "parsed": CapExceededBrief(
                recommendation="multi_month_path", rationale="Gradual is safer."
            ),
            "parsing_error": None,
            "raw": None,
        }
    )
    market_fake = _FakeStepLLM(
        {
            "parsed": MarketMoveBrief(
                likely_cause="market_shift", rationale="Both movers rose together."
            ),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_cap_brief_llm", lambda: cap_fake)
    monkeypatch.setattr("src.agent.get_market_brief_llm", lambda: market_fake)


# persist_node now calls get_connection() on every run, which would otherwise
# open (and create) data/staging.db. Autouse so every test gets a fresh
# in-memory DB instead, and no test writes to the real file.
@pytest.fixture(autouse=True)
def _mock_staging_db(monkeypatch):
    conn = sqlite3.connect(":memory:")
    staging.init_db(conn)
    monkeypatch.setattr("src.agent.get_connection", lambda: conn)
    yield conn
    conn.close()


# --- get_connection ---
def test_get_connection_lazy_then_creates_all_tables(tmp_path, monkeypatch):
    db_path = str(tmp_path / "staging.db")
    monkeypatch.setenv("STAGING_DB_PATH", db_path)
    get_connection.cache_clear()  # new: drop any connection cached by an earlier test

    assert not os.path.exists(db_path)

    conn = get_connection()
    try:
        assert os.path.exists(db_path)
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert tables == {"decisions", "monthly_state", "escalations", "llm_calls"}
    finally:
        conn.close()
        get_connection.cache_clear()


# --- provider selection: _build_chat_model / get_*_llm ---
@pytest.fixture(autouse=True)
def _clear_llm_client_caches():
    # get_step_llm/get_cap_brief_llm/get_market_brief_llm are lru_cache'd;
    # every other test in this file replaces them wholesale via
    # monkeypatch.setattr, so the cache is never actually consulted there.
    # The tests below call the real factories, so each must start and end
    # with a clean cache -- otherwise a client built under one provider in
    # one test would leak into the next.
    get_step_llm.cache_clear()
    get_cap_brief_llm.cache_clear()
    get_market_brief_llm.cache_clear()
    yield
    get_step_llm.cache_clear()
    get_cap_brief_llm.cache_clear()
    get_market_brief_llm.cache_clear()


def test_build_chat_model_bedrock_is_default_and_paired_with_bedrock_settings():
    model = _build_chat_model()
    assert isinstance(model, ChatBedrockConverse)
    assert model.model_id == get_settings().bedrock_model_id

    active = active_llm_config()
    assert active.provider == "bedrock"
    assert active.model_id == model.model_id


def test_build_chat_model_anthropic_is_paired_with_anthropic_settings(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL_ID", "claude-test-model")
    monkeypatch.setenv("ANTHROPIC_INPUT_PRICE_PER_MTOK", "4.0")
    monkeypatch.setenv("ANTHROPIC_OUTPUT_PRICE_PER_MTOK", "20.0")
    get_settings.cache_clear()

    model = _build_chat_model()

    assert isinstance(model, ChatAnthropic)
    assert model.model == "claude-test-model"
    assert model.anthropic_api_key.get_secret_value() == "sk-test-key"
    assert model.max_retries == 0

    active = active_llm_config()
    assert active == ("anthropic", "claude-test-model", 4.0, 20.0)
    assert active.model_id == model.model


def test_build_chat_model_anthropic_missing_key_raises_value_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_settings.cache_clear()

    with pytest.raises(ValueError, match="anthropic_api_key is not set"):
        _build_chat_model()


def test_build_chat_model_anthropic_sets_otel_env_default_without_override(
    monkeypatch,
):
    # langfuse/langfuse#18978 regression guard: building the anthropic
    # client must set ANTHROPIC_OPEN_TELEMETRY=false by default (os.environ,
    # not just Settings -- the SDK reads the real environment), but must
    # never clobber a value an operator already exported themselves.
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
    get_settings.cache_clear()

    monkeypatch.delenv("ANTHROPIC_OPEN_TELEMETRY", raising=False)
    _build_chat_model()
    assert os.environ["ANTHROPIC_OPEN_TELEMETRY"] == "false"

    monkeypatch.delenv("ANTHROPIC_OPEN_TELEMETRY", raising=False)
    monkeypatch.setenv("ANTHROPIC_OPEN_TELEMETRY", "true")
    _build_chat_model()
    assert os.environ["ANTHROPIC_OPEN_TELEMETRY"] == "true"


def test_get_step_llm_builds_from_the_active_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
    get_settings.cache_clear()

    wrapped = get_step_llm()

    # with_structured_output wraps the model; the original is reachable as
    # .first on the resulting RunnableSequence-like structure in langchain,
    # but it's simpler and just as conclusive to rebuild and compare types.
    assert isinstance(_build_chat_model(), ChatAnthropic)
    assert wrapped is get_step_llm()  # cached: same object on a second call


class _RecordingModel:
    """Fake chat model standing in for _build_chat_model()'s result: records
    the schema and kwargs with_structured_output was called with, instead
    of building a real (network-capable) structured-output runnable.
    """

    def __init__(self):
        self.calls = []

    def with_structured_output(self, schema, **kwargs):
        self.calls.append((schema, kwargs))
        return "sentinel"


@pytest.mark.parametrize(
    ("getter_name", "schema_cls"),
    [
        ("get_step_llm", StepDecision),
        ("get_cap_brief_llm", CapExceededBrief),
        ("get_market_brief_llm", MarketMoveBrief),
    ],
)
def test_each_getter_uses_json_schema_method_on_anthropic(
    monkeypatch, getter_name, schema_cls
):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
    get_settings.cache_clear()
    model = _RecordingModel()
    monkeypatch.setattr("src.agent._build_chat_model", lambda: model)

    getter = {
        "get_step_llm": get_step_llm,
        "get_cap_brief_llm": get_cap_brief_llm,
        "get_market_brief_llm": get_market_brief_llm,
    }[getter_name]
    result = getter()

    assert result == "sentinel"
    schema, kwargs = model.calls[0]
    assert schema is schema_cls
    assert kwargs == {"include_raw": True, "method": "json_schema"}


@pytest.mark.parametrize(
    ("getter_name", "schema_cls"),
    [
        ("get_step_llm", StepDecision),
        ("get_cap_brief_llm", CapExceededBrief),
        ("get_market_brief_llm", MarketMoveBrief),
    ],
)
def test_each_getter_passes_no_method_on_bedrock(monkeypatch, getter_name, schema_cls):
    # LLM_PROVIDER defaults to bedrock via conftest's autouse pin; no env
    # changes needed here.
    model = _RecordingModel()
    monkeypatch.setattr("src.agent._build_chat_model", lambda: model)

    getter = {
        "get_step_llm": get_step_llm,
        "get_cap_brief_llm": get_cap_brief_llm,
        "get_market_brief_llm": get_market_brief_llm,
    }[getter_name]
    result = getter()

    assert result == "sentinel"
    schema, kwargs = model.calls[0]
    assert schema is schema_cls
    assert kwargs == {"include_raw": True}


def test_with_structured_output_drops_numeric_constraints_under_json_schema():
    # Documents the real tradeoff _with_structured_output's docstring
    # describes: json_schema's wire format keeps step_pct's bounds only as
    # description text, not as enforced exclusiveMinimum/exclusiveMaximum --
    # unlike function_calling's tool schema, which keeps them as real
    # constraints. Guards against a future langchain-anthropic/anthropic
    # upgrade silently changing this tradeoff without anyone noticing.
    from langchain_anthropic.chat_models import (
        _convert_to_anthropic_output_config_format,
        convert_to_anthropic_tool,
    )

    tool_schema = convert_to_anthropic_tool(StepDecision)
    step_pct_tool_props = tool_schema["input_schema"]["properties"]["step_pct"]
    assert step_pct_tool_props["exclusiveMinimum"] == 0
    assert step_pct_tool_props["exclusiveMaximum"] == 0.05

    output_format = _convert_to_anthropic_output_config_format(StepDecision)
    step_pct_json_schema_props = output_format["schema"]["properties"]["step_pct"]
    assert "exclusiveMinimum" not in step_pct_json_schema_props
    assert "exclusiveMaximum" not in step_pct_json_schema_props
    assert "0" in step_pct_json_schema_props["description"]
    assert "0.05" in step_pct_json_schema_props["description"]


def test_json_schema_structured_output_treats_constraint_violation_as_invalid_output(
    monkeypatch,
):
    # Builds the REAL with_structured_output(method="json_schema") runnable
    # against a real ChatAnthropic instance -- only ChatAnthropic._agenerate
    # is patched, so no network call happens, but with_fallbacks,
    # PydanticOutputParser and the include_raw wrapping are all exercised
    # as they run in production. step_pct's bounds (0, 0.05) are exactly
    # the constraint test_with_structured_output_drops_numeric_constraints_
    # under_json_schema above shows is no longer sent to the API as an
    # enforced field -- this proves that weaker wire-level enforcement
    # doesn't weaken what invoke_with_retries actually accepts: a violating
    # first response is still caught locally and retried like any other
    # schema failure.
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    responses = iter(
        [
            AIMessage(content='{"step_pct": 0.5, "rationale": "too big"}'),
            AIMessage(content='{"step_pct": 0.03, "rationale": "fine"}'),
        ]
    )

    async def _fake_agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=next(responses))])

    monkeypatch.setattr(ChatAnthropic, "_agenerate", _fake_agenerate)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))

    model = ChatAnthropic(
        model_name="claude-sonnet-5-5", api_key="sk-test", max_retries=0
    )
    runnable = model.with_structured_output(
        StepDecision, include_raw=True, method="json_schema"
    )

    parsed, errors, attempts, usage = asyncio.run(invoke_with_retries(runnable, []))

    assert parsed.step_pct == 0.03
    assert attempts == 2
    assert len(errors) == 1
    assert usage[0]["outcome"] == "invalid_output"
    assert usage[1]["outcome"] == "ok"


class _AlwaysRateLimitedHandler(http.server.BaseHTTPRequestHandler):
    """A local stand-in for api.anthropic.com that always answers 429.

    request_count is a class attribute (not instance) because the server
    constructs a new handler instance per request.
    """

    request_count = 0

    def do_POST(self):
        type(self).request_count += 1
        body = (
            b'{"type":"error","error":'
            b'{"type":"rate_limit_error","message":"rate limited"}}'
        )
        self.send_response(429)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):  # noqa: A002
        pass  # silence BaseHTTPRequestHandler's default request logging


def test_chat_anthropic_max_retries_zero_proven_via_stub_server(monkeypatch):
    # Proves _build_chat_model's max_retries=0 for real: if the Anthropic
    # SDK's own default (2) were still active, each invoke_with_retries
    # attempt below would silently cost up to 3 real HTTP requests instead
    # of exactly 1, and this test would catch that as a request-count
    # mismatch (and take noticeably longer, from the SDK's own backoff).
    handler_cls = type("Handler", (_AlwaysRateLimitedHandler,), {"request_count": 0})
    server = http.server.HTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        monkeypatch.setenv("LLM_PROVIDER", "anthropic")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{port}")
        monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
        get_settings.cache_clear()

        llm = get_step_llm()
        parsed, errors, attempts, usage = asyncio.run(
            invoke_with_retries(llm, [HumanMessage(content="hi")])
        )

        assert parsed is None
        assert attempts == MAX_ATTEMPTS
        assert handler_cls.request_count == MAX_ATTEMPTS
    finally:
        server.shutdown()
        thread.join()


def _anthropic_exception(exc_cls):
    """Build a real instance of an anthropic.* exception class for testing
    invoke_with_retries' classification, without any network call.
    """
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    if issubclass(exc_cls, anthropic.APIConnectionError):
        if issubclass(exc_cls, anthropic.APITimeoutError):
            return exc_cls(request)
        return exc_cls(request=request)
    status_code = getattr(exc_cls, "status_code", 500)
    response = httpx2.Response(status_code, request=request)
    return exc_cls(f"{exc_cls.__name__} message", response=response, body=None)


class _RaisingLLM:
    """A fake llm.invoke that always raises the given exception instance."""

    def __init__(self, exc):
        self.exc = exc
        self.call_count = 0

    async def ainvoke(self, messages):
        self.call_count += 1
        raise self.exc


@pytest.mark.parametrize(
    "exc_cls",
    [
        anthropic.RateLimitError,
        anthropic.OverloadedError,
        anthropic.InternalServerError,
        anthropic.ServiceUnavailableError,
        anthropic.RequestTimeoutError,
        anthropic.APIConnectionError,
        anthropic.APITimeoutError,
    ],
)
def test_invoke_with_retries_anthropic_retryable_exceptions_retry_to_exhaustion(
    monkeypatch, exc_cls
):
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    fake = _RaisingLLM(_anthropic_exception(exc_cls))

    parsed, errors, attempts, usage = asyncio.run(invoke_with_retries(fake, []))

    assert parsed is None
    assert attempts == MAX_ATTEMPTS
    assert fake.call_count == MAX_ATTEMPTS
    assert errors == [exc_cls.__name__] * MAX_ATTEMPTS


@pytest.mark.parametrize(
    "exc_cls",
    [
        anthropic.BadRequestError,
        anthropic.AuthenticationError,
        anthropic.PermissionDeniedError,
        anthropic.NotFoundError,
    ],
)
def test_invoke_with_retries_anthropic_non_retryable_exceptions_stop_immediately(
    exc_cls,
):
    fake = _RaisingLLM(_anthropic_exception(exc_cls))

    parsed, errors, attempts, usage = asyncio.run(invoke_with_retries(fake, []))

    assert parsed is None
    assert attempts == 1
    assert fake.call_count == 1
    assert errors == [exc_cls.__name__]


def test_anthropic_retryable_exceptions_are_real_and_subclass_claims_hold():
    # Guards the comment on ANTHROPIC_RETRYABLE_EXCEPTIONS: every class it
    # names must exist in the installed anthropic SDK, and the subclass
    # relationships the comment claims (InternalServerError covers every
    # 5xx; APIConnectionError covers APITimeoutError) must actually hold.
    for cls in ANTHROPIC_RETRYABLE_EXCEPTIONS:
        assert issubclass(cls, anthropic.APIError)
    assert issubclass(anthropic.OverloadedError, anthropic.InternalServerError)
    assert issubclass(anthropic.ServiceUnavailableError, anthropic.InternalServerError)
    assert issubclass(anthropic.GatewayTimeoutError, anthropic.InternalServerError)
    assert issubclass(anthropic.HTTPNotImplementedError, anthropic.InternalServerError)
    assert issubclass(anthropic.APITimeoutError, anthropic.APIConnectionError)


# --- gate_node ---
def _gate_state(**overrides):
    state = {
        "run_id": "r1",
        "product_id": "g4",
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "observed_at": "2018-09-01T10:00:00Z",
        "observed_key": "2018-09-01T10:00:00Z",
    }
    state.update(overrides)
    return state


def test_gate_node_empty_db_proceeds(_mock_staging_db):
    result = asyncio.run(gate_node(_gate_state()))
    assert result == {"gate": "proceed"}


def test_gate_node_same_key_same_inputs_duplicate(_mock_staging_db):
    conn = _mock_staging_db
    state = _gate_state()
    input_hash = observation_fingerprint(
        state["comp_prices"], state["comp_ratings"], state["our_rating"]
    )
    inputs = {
        "comp_prices": state["comp_prices"],
        "comp_ratings": state["comp_ratings"],
        "our_rating": state["our_rating"],
    }
    staging.record_decision(
        conn,
        state["product_id"],
        state["observed_key"],
        "priced",
        42.5,
        None,
        "low",
        "Priced at 42.50.",
        None,
        input_hash,
        inputs,
    )
    result = asyncio.run(gate_node(state))
    assert result["gate"] == "duplicate"
    assert result["stored_decision"]["product_id"] == "g4"
    assert result["stored_decision"]["outcome"] == "priced"


def test_gate_node_same_key_different_comp_prices_conflict(_mock_staging_db):
    conn = _mock_staging_db
    state = _gate_state()
    stored_comp_prices = [80, 41, 35]
    stored_inputs = {
        "comp_prices": stored_comp_prices,
        "comp_ratings": state["comp_ratings"],
        "our_rating": state["our_rating"],
    }
    stored_input_hash = observation_fingerprint(
        stored_comp_prices, state["comp_ratings"], state["our_rating"]
    )
    staging.record_decision(
        conn,
        state["product_id"],
        state["observed_key"],
        "priced",
        42.5,
        None,
        "low",
        "Priced at 42.50.",
        None,
        stored_input_hash,
        stored_inputs,
    )
    result = asyncio.run(gate_node(state))
    assert result["gate"] == "conflict"
    assert result["escalation_cause"] == "data_conflict"
    assert result["tier"] == "medium"
    assert result["conflict"]["stored"] == stored_inputs
    assert result["conflict"]["incoming"] == {
        "comp_prices": state["comp_prices"],
        "comp_ratings": state["comp_ratings"],
        "our_rating": state["our_rating"],
    }
    assert result["conflict"]["stored_outcome"] == "priced"


def test_gate_node_new_key_open_escalation_held(_mock_staging_db):
    conn = _mock_staging_db
    staging.open_escalation(conn, "g4", "cap_exceeded")
    result = asyncio.run(gate_node(_gate_state()))
    assert result == {"gate": "held"}


def test_gate_node_same_key_same_inputs_and_open_escalation_still_duplicate(
    _mock_staging_db,
):
    conn = _mock_staging_db
    state = _gate_state()
    input_hash = observation_fingerprint(
        state["comp_prices"], state["comp_ratings"], state["our_rating"]
    )
    inputs = {
        "comp_prices": state["comp_prices"],
        "comp_ratings": state["comp_ratings"],
        "our_rating": state["our_rating"],
    }
    staging.record_decision(
        conn,
        state["product_id"],
        state["observed_key"],
        "priced",
        42.5,
        None,
        "low",
        "Priced at 42.50.",
        None,
        input_hash,
        inputs,
    )
    staging.open_escalation(conn, "g4", "cap_exceeded")
    result = asyncio.run(gate_node(state))
    assert result["gate"] == "duplicate"


def test_gate_node_duplicate_detected_across_different_spellings_of_same_instant(
    _mock_staging_db,
):
    conn = _mock_staging_db
    state = _gate_state()
    input_hash = observation_fingerprint(
        state["comp_prices"], state["comp_ratings"], state["our_rating"]
    )
    inputs = {
        "comp_prices": state["comp_prices"],
        "comp_ratings": state["comp_ratings"],
        "our_rating": state["our_rating"],
    }
    staging.record_decision(
        conn,
        state["product_id"],
        state["observed_key"],
        "priced",
        42.5,
        None,
        "low",
        "Priced at 42.50.",
        None,
        input_hash,
        inputs,
    )

    # Same instant, spelled with a +05:30 offset instead of Z -- must still
    # resolve to the same canonical key and be found as a duplicate.
    resent_observed_at = "2018-09-01T15:30:00+05:30"
    resent_key = canonical_timestamp(validate_observed_at("g4", resent_observed_at))
    resent_state = _gate_state(observed_at=resent_observed_at, observed_key=resent_key)
    result = asyncio.run(gate_node(resent_state))
    assert result["gate"] == "duplicate"


# --- route_gate ---
def test_route_gate_duplicate():
    assert route_gate({"gate": "duplicate"}) == "duplicate"


def test_route_gate_conflict():
    assert route_gate({"gate": "conflict"}) == "conflict"


def test_route_gate_held():
    assert route_gate({"gate": "held"}) == "held"


def test_route_gate_proceed():
    assert route_gate({"gate": "proceed"}) == "proceed"


def test_route_gate_unknown_raises():
    with pytest.raises(ValueError):
        route_gate({"gate": "something_else"})


# --- escalate_node ---
def test_escalate_node_competitor_move_single_trigger():
    state = {
        "escalation_cause": "competitor_move",
        "triggered": [
            {
                "index": 0,
                "comp_price_new": 100,
                "comp_price_prev": 74,
                "percent_change": 35.1,
            }
        ],
        "comp_prices": [100, 39.5, 39.0],
        "prev_comp_prices": [74, 39.24, 39.24],
    }
    result = asyncio.run(escalate_node(state))
    assert result["needs_brief"] is False
    assert result["brief"] is None
    assert set(result["detail_pack"].keys()) == {
        "triggered",
        "comp_prices",
        "prev_comp_prices",
    }


def test_escalate_node_competitor_move_double_trigger():
    state = {
        "run_id": "r1",
        "product_id": "g4",
        "observed_key": "2018-09-01T10:00:00Z",
        "escalation_cause": "competitor_move",
        "triggered": [
            {
                "index": 0,
                "comp_price_new": 100,
                "comp_price_prev": 74,
                "percent_change": 35.1,
            },
            {
                "index": 1,
                "comp_price_new": 55,
                "comp_price_prev": 39.24,
                "percent_change": 40.2,
            },
        ],
        "comp_prices": [100, 55, 39.0],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "percent_diff": [35.1, 40.2, -0.6],
    }
    result = asyncio.run(escalate_node(state))
    assert result["needs_brief"] is True


def _cap_escalation_state(**overrides):
    state = {
        "run_id": "r1",
        "product_id": "g4",
        "observed_key": "2018-09-01T10:00:00Z",
        "escalation_cause": "cap_exceeded",
        "target_price": 40,
        "target_label": "high",
        "target_source": "band",
        "anchor": 30,
        "x_anchor": 33.33,
        "current_price": 39,
        "band": {"low": 35, "mid": 57.5, "high": 80},
        "gap": -0.1,
        "min_price": 1,
        "max_price": 1000,
        "our_rating": 4.0,
        "comp_details": [
            {"comp_price": 35, "comp_rating": 4.0},
            {"comp_price": 80, "comp_rating": 3.5},
        ],
    }
    state.update(overrides)
    return state


def test_escalate_node_cap_exceeded():
    result = asyncio.run(escalate_node(_cap_escalation_state()))
    assert result["needs_brief"] is True
    assert set(result["detail_pack"].keys()) == {
        "target_price",
        "target_source",
        "anchor",
        "x_anchor",
        "current_price",
        "band",
        "gap",
    }


def test_escalate_node_unknown_cause():
    with pytest.raises(ValueError):
        asyncio.run(escalate_node({"escalation_cause": "something_else"}))


def test_escalate_node_missing_cause():
    with pytest.raises(ValueError):
        asyncio.run(escalate_node({}))


def test_escalate_node_budget_exceeded_no_brief_detail_pack_has_budget(monkeypatch):
    monkeypatch.setenv("MAX_RUN_COST_USD", "2.5")
    result = asyncio.run(
        escalate_node(
            {"run_id": "r1", "product_id": "g4", "escalation_cause": "budget_exceeded"}
        )
    )
    assert result["needs_brief"] is False
    assert result["brief"] is None
    assert result["detail_pack"] == {"max_run_cost_usd": 2.5}
    assert "brief_errors" not in result
    assert "llm_usage" not in result


def test_escalate_node_cap_exceeded_brief_filled():
    result = asyncio.run(escalate_node(_cap_escalation_state()))
    assert result["brief"] == {
        "recommendation": "multi_month_path",
        "rationale": "Gradual is safer.",
    }
    assert result["brief_errors"] == []
    assert result["brief_attempts"] == 1
    assert result["llm_usage"] == [
        {
            "attempt": 1,
            "input_tokens": None,
            "output_tokens": None,
            "request_id": None,
            "outcome": "ok",
            "call": "cap_brief",
        }
    ]


def test_escalate_node_cap_exceeded_brief_skipped_when_budget_exhausted(
    monkeypatch, _mock_staging_db, capsys
):
    monkeypatch.setenv("MAX_RUN_COST_USD", "1.0")
    staging.record_llm_calls(
        _mock_staging_db,
        [
            (
                "r1",
                "g4",
                "2018-09-01T10:00:00Z",
                "step",
                1,
                1000,
                200,
                "ok",
                "req-1",
                3.0,
                15.0,
                1.0,
                "bedrock",
                "global.anthropic.claude-sonnet-4-6",
            )
        ],
    )
    fake = _FakeStepLLM(
        {
            "parsed": CapExceededBrief(
                recommendation="multi_month_path", rationale="x"
            ),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_cap_brief_llm", lambda: fake)
    configure_logging()

    result = asyncio.run(escalate_node(_cap_escalation_state()))

    # The escalation itself (cause, detail_pack, needs_brief) proceeds
    # unchanged -- only the brief call is skipped.
    assert result["needs_brief"] is True
    assert result["brief"] is None
    assert "brief_errors" not in result
    assert "brief_attempts" not in result
    assert "llm_usage" not in result
    assert fake.call_count == 0

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    budget_lines = [line for line in lines if line["event"] == "budget_exceeded"]
    assert len(budget_lines) == 1
    assert budget_lines[0]["level"] == "WARNING"
    assert budget_lines[0]["run_id"] == "r1"
    assert budget_lines[0]["product_id"] == "g4"
    assert budget_lines[0]["call"] == "cap_brief"


def test_escalate_node_cap_exceeded_brief_appends_to_existing_usage():
    # cap_exceeded never follows a step call in practice, but escalate_node
    # must still append to (never overwrite) whatever usage is already there.
    prior_usage = [
        {
            "attempt": 1,
            "input_tokens": 10,
            "output_tokens": 2,
            "request_id": "req-0",
            "outcome": "ok",
            "call": "step",
        }
    ]
    result = asyncio.run(escalate_node(_cap_escalation_state(llm_usage=prior_usage)))
    assert result["llm_usage"] == [
        prior_usage[0],
        {
            "attempt": 1,
            "input_tokens": None,
            "output_tokens": None,
            "request_id": None,
            "outcome": "ok",
            "call": "cap_brief",
        },
    ]


def test_escalate_node_competitor_move_double_trigger_brief_filled():
    state = {
        "run_id": "r1",
        "product_id": "g4",
        "observed_key": "2018-09-01T10:00:00Z",
        "escalation_cause": "competitor_move",
        "triggered": [
            {
                "index": 0,
                "comp_price_new": 100,
                "comp_price_prev": 74,
                "percent_change": 35.1,
            },
            {
                "index": 1,
                "comp_price_new": 55,
                "comp_price_prev": 39.24,
                "percent_change": 40.2,
            },
        ],
        "comp_prices": [100, 55, 39.0],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "percent_diff": [35.1, 40.2, -0.6],
    }
    result = asyncio.run(escalate_node(state))
    assert result["brief"] == {
        "likely_cause": "market_shift",
        "rationale": "Both movers rose together.",
    }
    assert result["brief_errors"] == []
    assert result["brief_attempts"] == 1
    assert result["llm_usage"] == [
        {
            "attempt": 1,
            "input_tokens": None,
            "output_tokens": None,
            "request_id": None,
            "outcome": "ok",
            "call": "market_brief",
        }
    ]


def test_escalate_node_competitor_move_brief_skipped_when_budget_exhausted(
    monkeypatch, _mock_staging_db, capsys
):
    monkeypatch.setenv("MAX_RUN_COST_USD", "1.0")
    staging.record_llm_calls(
        _mock_staging_db,
        [
            (
                "r1",
                "g4",
                "2018-09-01T10:00:00Z",
                "step",
                1,
                1000,
                200,
                "ok",
                "req-1",
                3.0,
                15.0,
                1.0,
                "bedrock",
                "global.anthropic.claude-sonnet-4-6",
            )
        ],
    )
    fake = _FakeStepLLM(
        {
            "parsed": MarketMoveBrief(likely_cause="market_shift", rationale="x"),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_market_brief_llm", lambda: fake)
    configure_logging()

    state = {
        "run_id": "r1",
        "product_id": "g4",
        "escalation_cause": "competitor_move",
        "triggered": [
            {
                "index": 0,
                "comp_price_new": 100,
                "comp_price_prev": 74,
                "percent_change": 35.1,
            },
            {
                "index": 1,
                "comp_price_new": 55,
                "comp_price_prev": 39.24,
                "percent_change": 40.2,
            },
        ],
        "comp_prices": [100, 55, 39.0],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "percent_diff": [35.1, 40.2, -0.6],
    }
    result = asyncio.run(escalate_node(state))

    assert result["needs_brief"] is True
    assert result["brief"] is None
    assert "brief_errors" not in result
    assert fake.call_count == 0

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    budget_lines = [line for line in lines if line["event"] == "budget_exceeded"]
    assert len(budget_lines) == 1
    assert budget_lines[0]["call"] == "market_brief"


def test_escalate_node_competitor_move_single_trigger_no_brief_keys():
    state = {
        "escalation_cause": "competitor_move",
        "triggered": [
            {
                "index": 0,
                "comp_price_new": 100,
                "comp_price_prev": 74,
                "percent_change": 35.1,
            }
        ],
        "comp_prices": [100, 39.5, 39.0],
        "prev_comp_prices": [74, 39.24, 39.24],
    }
    result = asyncio.run(escalate_node(state))
    assert result["brief"] is None
    assert "brief_errors" not in result
    assert "brief_attempts" not in result


def test_escalate_node_llm_failed_no_brief_keys():
    prior_usage = [
        {
            "attempt": 1,
            "input_tokens": 120,
            "output_tokens": 40,
            "request_id": "req-1",
            "outcome": "invalid_output",
            "call": "step",
        }
    ]
    state = {
        "escalation_cause": "llm_failed",
        "llm_errors": ["ThrottlingException: failure"] * 3,
        "llm_attempts": 3,
        "llm_usage": prior_usage,
    }
    result = asyncio.run(escalate_node(state))
    assert result["needs_brief"] is False
    assert result["brief"] is None
    assert "brief_errors" not in result
    assert "brief_attempts" not in result
    # llm_failed never calls a brief, so escalate_node must not touch
    # llm_usage at all -- the step call's usage passes through the state
    # merge untouched instead of being overwritten.
    assert "llm_usage" not in result


def test_escalate_node_data_conflict_no_brief():
    conflict = {
        "stored": {
            "comp_prices": [80, 40, 35],
            "comp_ratings": [4.5, 4.0, 3.8],
            "our_rating": 4.0,
        },
        "incoming": {
            "comp_prices": [80, 41, 35],
            "comp_ratings": [4.5, 4.0, 3.8],
            "our_rating": 4.0,
        },
        "stored_outcome": "priced",
    }
    state = {"escalation_cause": "data_conflict", "conflict": conflict}
    result = asyncio.run(escalate_node(state))
    assert result["detail_pack"] == conflict
    assert result["needs_brief"] is False
    assert result["brief"] is None
    assert "brief_errors" not in result
    assert "brief_attempts" not in result


def test_escalate_node_cap_exceeded_brief_fails_detail_pack_unchanged(monkeypatch):
    fake = _FakeStepLLM([{"parsed": None, "parsing_error": None, "raw": None}] * 3)
    monkeypatch.setattr("src.agent.get_cap_brief_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    result = asyncio.run(escalate_node(_cap_escalation_state()))
    assert result["brief"] is None
    assert result["brief_errors"] == ["invalid output: no structured answer"] * 3
    assert result["brief_attempts"] == 3
    assert set(result["detail_pack"].keys()) == {
        "target_price",
        "target_source",
        "anchor",
        "x_anchor",
        "current_price",
        "band",
        "gap",
    }
    assert result["llm_usage"] == [
        {
            "attempt": attempt,
            "input_tokens": None,
            "output_tokens": None,
            "request_id": None,
            "outcome": "invalid_output",
            "call": "cap_brief",
        }
        for attempt in (1, 2, 3)
    ]


# --- competitor_move_check_node ---
def test_competitor_move_check_node_sets_cause_on_trigger():
    state = {
        "product_id": "g4",
        "comp_prices": [100, 39.5, 39.0],
        "prev_comp_prices": [74, 39.24, 39.24],
    }
    result = competitor_move_check_node(state)
    assert result["escalation_cause"] == "competitor_move"
    assert result["action"] == "trigger"


def test_competitor_move_check_node_no_cause_on_proceed():
    state = {
        "product_id": "g4",
        "comp_prices": [105, 120, 90],
        "prev_comp_prices": [100, 100, 100],
    }
    result = competitor_move_check_node(state)
    assert "escalation_cause" not in result
    assert result["action"] == "proceed"


def test_competitor_move_check_node_no_cause_on_none():
    state = {
        "product_id": "g4",
        "comp_prices": [101, 100, 99],
        "prev_comp_prices": [100, 100, 100],
    }
    result = competitor_move_check_node(state)
    assert "escalation_cause" not in result
    assert result["action"] == "none"


# --- check_move_size_node ---
def test_check_move_size_node_sets_cause_on_escalate():
    state = {"target_price": 40, "anchor": 30, "target_source": "band"}
    result = check_move_size_node(state)
    assert result["escalation_cause"] == "cap_exceeded"
    assert result["path"] == "escalate"


def test_check_move_size_node_no_cause_on_llm():
    state = {"target_price": 40, "anchor": 39, "target_source": "band"}
    result = check_move_size_node(state)
    assert "escalation_cause" not in result
    assert result["path"] == "llm"


def test_check_move_size_node_no_cause_on_direct():
    state = {"target_price": 40, "anchor": 37, "target_source": "band"}
    result = check_move_size_node(state)
    assert "escalation_cause" not in result
    assert result["path"] == "direct"


def test_check_move_size_node_tie_source_still_escalates():
    state = {"target_price": 40, "anchor": 30, "target_source": "tie_match"}
    result = check_move_size_node(state)
    assert result["path"] == "escalate"
    assert result["escalation_cause"] == "cap_exceeded"


def test_check_move_size_node_tie_match_overrides_llm_to_direct():
    state = {"target_price": 40, "anchor": 39, "target_source": "tie_match"}
    result = check_move_size_node(state)
    assert result["path"] == "direct"
    assert "escalation_cause" not in result


def test_check_move_size_node_tie_undercut_overrides_llm_to_direct():
    state = {"target_price": 40, "anchor": 39, "target_source": "tie_undercut"}
    result = check_move_size_node(state)
    assert result["path"] == "direct"
    assert "escalation_cause" not in result


# --- run_budget_exhausted ---
def test_run_budget_exhausted_below_budget_is_false(monkeypatch, _mock_staging_db):
    monkeypatch.setenv("MAX_RUN_COST_USD", "1.0")
    staging.record_llm_calls(
        _mock_staging_db,
        [
            (
                "r1",
                "g4",
                "2018-09-01T10:00:00Z",
                "step",
                1,
                1000,
                200,
                "ok",
                "req-1",
                3.0,
                15.0,
                0.5,
                "bedrock",
                "global.anthropic.claude-sonnet-4-6",
            )
        ],
    )
    assert run_budget_exhausted("r1") is False


def test_run_budget_exhausted_at_budget_is_true(monkeypatch, _mock_staging_db):
    monkeypatch.setenv("MAX_RUN_COST_USD", "1.0")
    staging.record_llm_calls(
        _mock_staging_db,
        [
            (
                "r1",
                "g4",
                "2018-09-01T10:00:00Z",
                "step",
                1,
                1000,
                200,
                "ok",
                "req-1",
                3.0,
                15.0,
                1.0,
                "bedrock",
                "global.anthropic.claude-sonnet-4-6",
            )
        ],
    )
    assert run_budget_exhausted("r1") is True


def test_run_budget_exhausted_above_budget_is_true(monkeypatch, _mock_staging_db):
    monkeypatch.setenv("MAX_RUN_COST_USD", "1.0")
    staging.record_llm_calls(
        _mock_staging_db,
        [
            (
                "r1",
                "g4",
                "2018-09-01T10:00:00Z",
                "step",
                1,
                1000,
                200,
                "ok",
                "req-1",
                3.0,
                15.0,
                1.5,
                "bedrock",
                "global.anthropic.claude-sonnet-4-6",
            )
        ],
    )
    assert run_budget_exhausted("r1") is True


# --- llm_step_size_node (get_step_llm mocked; no test may call Bedrock) ---
def _llm_state(**overrides):
    state = {
        "run_id": "r1",
        "product_id": "g4",
        "observed_key": "2018-09-01T10:00:00Z",
        "current_price": 90,
        "target_price": 96,
        "anchor": 92,
        "our_rating": 4.0,
        "comp_details": [
            {"comp_price": 98, "comp_rating": 4.5},
            {"comp_price": 92, "comp_rating": 4.0},
            {"comp_price": 80, "comp_rating": 3.5},
        ],
    }
    state.update(overrides)
    return state


def test_llm_step_size_node_success(monkeypatch):
    fake = _FakeStepLLM(
        {
            "parsed": StepDecision(
                step_pct=0.02, rationale="Room below the higher-rated competitor at 98."
            ),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    result = asyncio.run(llm_step_size_node(_llm_state()))
    assert result == {
        "llm_step_pct": 0.02,
        "llm_rationale": "Room below the higher-rated competitor at 98.",
        "llm_attempts": 1,
        "llm_errors": [],
        "llm_usage": [
            {
                "attempt": 1,
                "input_tokens": None,
                "output_tokens": None,
                "request_id": None,
                "outcome": "ok",
                "call": "step",
            }
        ],
    }


def test_llm_step_size_node_parsing_error_escalates(monkeypatch):
    fake = _FakeStepLLM(
        {"parsed": None, "parsing_error": ValueError("bad output"), "raw": None}
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    result = asyncio.run(llm_step_size_node(_llm_state()))
    assert result["escalation_cause"] == "llm_failed"
    assert fake.call_count == 3
    assert result["llm_errors"] == ["invalid output: failed schema validation"] * 3
    assert [record["call"] for record in result["llm_usage"]] == ["step"] * 3
    assert [record["attempt"] for record in result["llm_usage"]] == [1, 2, 3]


def test_llm_step_size_node_logs_retry_and_failed_with_run_id_and_product_id(
    monkeypatch, capsys
):
    fake = _FakeStepLLM(
        {"parsed": None, "parsing_error": ValueError("bad output"), "raw": None}
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    configure_logging()

    asyncio.run(llm_step_size_node(_llm_state(run_id="r1", product_id="g4")))

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines  # llm_retry x2 + llm_failed
    assert all(line["run_id"] == "r1" for line in lines)
    assert all(line["product_id"] == "g4" for line in lines)


def test_llm_step_size_node_parsed_none_no_error_escalates(monkeypatch):
    fake = _FakeStepLLM({"parsed": None, "parsing_error": None, "raw": None})
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    result = asyncio.run(llm_step_size_node(_llm_state()))
    assert result["escalation_cause"] == "llm_failed"
    assert fake.call_count == 3
    assert result["llm_errors"] == ["invalid output: no structured answer"] * 3
    assert result["llm_usage"] == [
        {
            "attempt": attempt,
            "input_tokens": None,
            "output_tokens": None,
            "request_id": None,
            "outcome": "invalid_output",
            "call": "step",
        }
        for attempt in (1, 2, 3)
    ]


def test_llm_step_size_node_at_target_no_call(monkeypatch):
    fake = _FakeStepLLM(
        {
            "parsed": StepDecision(step_pct=0.02, rationale="x"),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    result = asyncio.run(
        llm_step_size_node(_llm_state(current_price=96, target_price=96))
    )
    assert result == {}
    assert fake.messages is None


def test_llm_step_size_node_at_target_shortcut_never_touches_the_db(monkeypatch):
    # The at-target shortcut must return before run_budget_exhausted ever
    # calls get_connection(); this proves it, instead of just checking
    # nothing got written (which a read-only touch wouldn't catch).
    def _boom():
        raise AssertionError("get_connection must not be called when already at target")

    monkeypatch.setattr("src.agent.get_connection", _boom)

    result = asyncio.run(
        llm_step_size_node(_llm_state(current_price=96, target_price=96))
    )

    assert result == {}


def test_llm_step_size_node_budget_exhausted_escalates_without_calling_llm(
    monkeypatch, _mock_staging_db, capsys
):
    monkeypatch.setenv("MAX_RUN_COST_USD", "1.0")
    staging.record_llm_calls(
        _mock_staging_db,
        [
            (
                "r1",
                "g4",
                "2018-09-01T10:00:00Z",
                "step",
                1,
                1000,
                200,
                "ok",
                "req-1",
                3.0,
                15.0,
                1.0,
                "bedrock",
                "global.anthropic.claude-sonnet-4-6",
            )
        ],
    )
    fake = _FakeStepLLM(
        {
            "parsed": StepDecision(step_pct=0.02, rationale="x"),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    configure_logging()

    result = asyncio.run(llm_step_size_node(_llm_state()))

    assert result == {
        "escalate": True,
        "tier": "medium",
        "escalation_cause": "budget_exceeded",
    }
    assert fake.call_count == 0

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    budget_lines = [line for line in lines if line["event"] == "budget_exceeded"]
    assert len(budget_lines) == 1
    assert budget_lines[0]["level"] == "WARNING"
    assert budget_lines[0]["run_id"] == "r1"
    assert budget_lines[0]["product_id"] == "g4"
    assert budget_lines[0]["call"] == "step"


# --- immediate per-attempt usage writes (on_usage), and what survives a crash ---
def test_llm_step_size_node_crash_on_attempt_two_keeps_attempt_one_row(
    monkeypatch, _mock_staging_db
):
    # Attempt 1 answers with invalid output and gets its row written
    # immediately; attempt 2 then crashes outright (not a retryable LLM
    # error, so invoke_with_retries never catches it). Only attempt 1's
    # row should exist afterward -- this is the behavior the immediate
    # write is for: a crash mid-run must not lose a paid attempt's cost.
    conn = _mock_staging_db
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    fake = _FakeStepLLM(
        [
            {
                "parsed": None,
                "parsing_error": ValueError("bad output"),
                "raw": _raw(input_tokens=10, output_tokens=2, request_id="req-1"),
            },
            RuntimeError("simulated crash"),
        ]
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)

    with pytest.raises(RuntimeError, match="simulated crash"):
        asyncio.run(llm_step_size_node(_llm_state()))

    rows = conn.execute("SELECT call, attempt, outcome FROM llm_calls").fetchall()
    assert rows == [("step", 1, "invalid_output")]


def test_llm_step_size_node_no_structured_answer_attempt_writes_cost_row(
    monkeypatch, _mock_staging_db
):
    # A paid attempt with no structured answer must still save its cost,
    # otherwise the run budget adds up too little.
    conn = _mock_staging_db
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    fake = _FakeStepLLM(
        [
            {
                "parsed": None,
                "parsing_error": None,
                "raw": _raw(input_tokens=10, output_tokens=2, request_id="req-1"),
            },
            {
                "parsed": StepDecision(step_pct=0.02, rationale="x"),
                "parsing_error": None,
                "raw": _raw(input_tokens=12, output_tokens=3, request_id="req-2"),
            },
        ]
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)

    asyncio.run(llm_step_size_node(_llm_state()))

    rows = conn.execute("SELECT call, attempt, outcome FROM llm_calls").fetchall()
    assert rows == [("step", 1, "invalid_output"), ("step", 2, "ok")]


def test_persist_node_crash_after_successful_step_call_keeps_cost_row(
    monkeypatch, _mock_staging_db
):
    # The step call already wrote its cost row (on_usage) before persist_node
    # ever ran. If persist_node itself then crashes, that earlier row must
    # still be there, even though no decision was ever saved.
    conn = _mock_staging_db
    fake = _FakeStepLLM(
        {
            "parsed": StepDecision(step_pct=0.02, rationale="x"),
            "parsing_error": None,
            "raw": _raw(input_tokens=10, output_tokens=2, request_id="req-1"),
        }
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    llm_result = asyncio.run(llm_step_size_node(_llm_state()))
    assert conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0] == 1

    def crash(*args, **kwargs):
        raise RuntimeError("simulated crash")

    monkeypatch.setattr("src.agent.staging.record_decision", crash)

    state = {
        "product_id": "g4",
        "observed_at": "2018-09-01T10:00:00Z",
        "observed_key": "2018-09-01T10:00:00Z",
        "observed_date": datetime(2018, 9, 1, 10, 0, tzinfo=UTC),
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "price": 93.84,
        "current_price": 90,
        "anchor": 92,
        "action": "proceed",
        "reason": "Priced at 93.84.",
        **llm_result,
    }
    with pytest.raises(RuntimeError, match="simulated crash"):
        asyncio.run(persist_node(state))

    assert conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0


def test_app_invoke_cost_save_failure_stops_run_before_persist(
    monkeypatch, _mock_staging_db
):
    # If writing a cost row itself fails, the run must stop right there:
    # the error propagates out of the graph, the LLM is never retried
    # because of it, and nothing for this observation reaches persist_node.
    conn = _mock_staging_db
    fake = _FakeStepLLM(_step_decision_result())
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)

    def crash(*args, **kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr("src.agent.staging.record_llm_calls", crash)

    with pytest.raises(RuntimeError, match="db down"):
        asyncio.run(app.ainvoke(_llm_proceed_state()))

    assert fake.call_count == 1
    assert conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0


def test_app_invoke_step_invalid_then_ok_writes_exactly_two_llm_calls_rows(
    monkeypatch, _mock_staging_db
):
    conn = _mock_staging_db
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    fake = _FakeStepLLM(
        [
            {
                "parsed": None,
                "parsing_error": ValueError("bad output"),
                "raw": _raw(input_tokens=10, output_tokens=2, request_id="req-1"),
            },
            _step_decision_result(),
        ]
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)

    asyncio.run(app.ainvoke(_llm_proceed_state()))

    rows = conn.execute(
        "SELECT call, attempt FROM llm_calls ORDER BY attempt"
    ).fetchall()
    assert rows == [("step", 1), ("step", 2)]


def test_llm_step_size_node_human_text_upward(monkeypatch):
    fake = _FakeStepLLM(
        {
            "parsed": StepDecision(step_pct=0.02, rationale="x"),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    asyncio.run(
        llm_step_size_node(_llm_state(current_price=90, target_price=96, anchor=92))
    )
    human_text = fake.messages[1].content
    assert "Direction: up" in human_text
    assert "Current price: 90.00" in human_text
    assert "Target price: 96.00" in human_text
    assert "Anchor price: 92.00" in human_text
    assert f"{abs(96 - 90) / 92:.4f}" in human_text


def test_llm_step_size_node_human_text_downward(monkeypatch):
    fake = _FakeStepLLM(
        {
            "parsed": StepDecision(step_pct=0.02, rationale="x"),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    asyncio.run(
        llm_step_size_node(_llm_state(current_price=96, target_price=90, anchor=92))
    )
    human_text = fake.messages[1].content
    assert "Direction: down" in human_text


def test_llm_step_size_node_system_prompt_sent(monkeypatch):
    fake = _FakeStepLLM(
        {
            "parsed": StepDecision(step_pct=0.02, rationale="x"),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    asyncio.run(llm_step_size_node(_llm_state()))
    assert fake.messages[0].content == STEP_SIZE_SYSTEM_PROMPT


def test_build_competitors_text_labels():
    comp_details = [
        {"comp_price": 98, "comp_rating": 4.5},
        {"comp_price": 92, "comp_rating": 4.0},
        {"comp_price": 80, "comp_rating": 3.5},
    ]
    text = build_competitors_text(4.0, comp_details)
    lines = text.split("\n")
    assert lines[0] == "- Competitor 1: price 98.00, rating 4.5 (rated higher than us)"
    assert lines[1] == "- Competitor 2: price 92.00, rating 4.0 (rated the same as us)"
    assert lines[2] == "- Competitor 3: price 80.00, rating 3.5 (rated lower than us)"


# --- describe_target ---
def test_describe_target_band():
    assert (
        describe_target("band", "high")
        == "the high point of the competitor price band, set by our rating position"
    )


def test_describe_target_tie_match():
    assert (
        describe_target("tie_match", "mid")
        == "matches the price of a competitor rated the same as us"
    )


def test_describe_target_tie_undercut():
    assert (
        describe_target("tie_undercut", "mid")
        == "just below the cheapest competitor rated higher than us"
    )


def test_describe_target_top_premium():
    assert (
        describe_target("top_premium", "high")
        == "a premium above the band's high end, because we are rated above every competitor"
    )


def test_describe_target_unknown_raises():
    with pytest.raises(ValueError):
        describe_target("mystery", "mid")


# --- build_market_move_text ---
def test_build_market_move_text_two_triggered():
    comp_prices = [100, 55, 48]
    prev_comp_prices = [74, 39.24, 50]
    comp_ratings = [4.5, 4.0, 3.8]
    percent_diff = [35.1, 40.2, -4.0]
    triggered = [
        {
            "index": 0,
            "comp_price_new": 100,
            "comp_price_prev": 74,
            "percent_change": 35.1,
        },
        {
            "index": 1,
            "comp_price_new": 55,
            "comp_price_prev": 39.24,
            "percent_change": 40.2,
        },
    ]
    text = build_market_move_text(
        comp_prices, prev_comp_prices, comp_ratings, percent_diff, triggered
    )
    lines = text.split("\n")
    assert (
        lines[0] == "- Competitor 1: 74.00 -> 100.00 (+35.1%), rating 4.5 [moved 30%+]"
    )
    assert (
        lines[1] == "- Competitor 2: 39.24 -> 55.00 (+40.2%), rating 4.0 [moved 30%+]"
    )
    assert lines[2] == "- Competitor 3: 50.00 -> 48.00 (-4.0%), rating 3.8"


# --- _cap_brief (get_cap_brief_llm mocked; no test may call Bedrock) ---
def _cap_brief_state(**overrides):
    state = {
        "run_id": "r1",
        "product_id": "g4",
        "observed_key": "2018-09-01T10:00:00Z",
        "current_price": 90,
        "anchor": 90,
        "target_price": 120,
        "x_anchor": 33.3,
        "min_price": 50,
        "max_price": 150,
        "our_rating": 4.0,
        "target_source": "band",
        "target_label": "high",
        "band": {"low": 100, "mid": 110, "high": 120},
        "comp_details": [
            {"comp_price": 100, "comp_rating": 4.5},
            {"comp_price": 120, "comp_rating": 3.5},
        ],
    }
    state.update(overrides)
    return state


def test_cap_brief_success(monkeypatch):
    fake = _FakeStepLLM(
        {
            "parsed": CapExceededBrief(
                recommendation="multi_month_path", rationale="Gradual is safer."
            ),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_cap_brief_llm", lambda: fake)
    brief, errors, attempts, usage = asyncio.run(_cap_brief(_cap_brief_state()))
    assert brief == {
        "recommendation": "multi_month_path",
        "rationale": "Gradual is safer.",
    }
    assert errors == []
    assert attempts == 1
    assert usage == [
        {
            "attempt": 1,
            "input_tokens": None,
            "output_tokens": None,
            "request_id": None,
            "outcome": "ok",
            "call": "cap_brief",
        }
    ]


def test_cap_brief_three_failures_returns_none(monkeypatch):
    fake = _FakeStepLLM([{"parsed": None, "parsing_error": None, "raw": None}] * 3)
    monkeypatch.setattr("src.agent.get_cap_brief_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    brief, errors, attempts, usage = asyncio.run(_cap_brief(_cap_brief_state()))
    assert brief is None
    assert errors == ["invalid output: no structured answer"] * 3
    assert attempts == 3


def test_cap_brief_logs_failure_with_run_id_and_product_id(monkeypatch, capsys):
    fake = _FakeStepLLM([{"parsed": None, "parsing_error": None, "raw": None}] * 3)
    monkeypatch.setattr("src.agent.get_cap_brief_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    configure_logging()

    asyncio.run(_cap_brief(_cap_brief_state(run_id="r1", product_id="g4")))

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines  # llm_retry x2 + llm_failed
    assert all(line["run_id"] == "r1" for line in lines)
    assert all(line["product_id"] == "g4" for line in lines)


def test_cap_brief_human_message_contains_months_and_target_reason(monkeypatch):
    fake = _FakeStepLLM(
        {
            "parsed": CapExceededBrief(
                recommendation="one_time_jump", rationale="Close enough."
            ),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_cap_brief_llm", lambda: fake)
    state = _cap_brief_state()
    asyncio.run(_cap_brief(state))
    human_text = fake.messages[1].content
    assert "Months needed at the cap: 4" in human_text
    assert describe_target(state["target_source"], state["target_label"]) in human_text


def test_cap_brief_records_llm_calls_row_tagged_cap_brief(
    monkeypatch, _mock_staging_db
):
    conn = _mock_staging_db
    fake = _FakeStepLLM(
        {
            "parsed": CapExceededBrief(
                recommendation="multi_month_path", rationale="Gradual is safer."
            ),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_cap_brief_llm", lambda: fake)
    asyncio.run(_cap_brief(_cap_brief_state()))
    row = conn.execute("SELECT call FROM llm_calls").fetchone()
    assert row == ("cap_brief",)


# --- _market_brief (get_market_brief_llm mocked; no test may call Bedrock) ---
def _market_brief_state(**overrides):
    state = {
        "run_id": "r1",
        "product_id": "g4",
        "observed_key": "2018-09-01T10:00:00Z",
        "comp_prices": [100, 55, 48],
        "prev_comp_prices": [74, 39.24, 50],
        "comp_ratings": [4.5, 4.0, 3.8],
        "percent_diff": [35.1, 40.2, -4.0],
        "triggered": [
            {
                "index": 0,
                "comp_price_new": 100,
                "comp_price_prev": 74,
                "percent_change": 35.1,
            },
            {
                "index": 1,
                "comp_price_new": 55,
                "comp_price_prev": 39.24,
                "percent_change": 40.2,
            },
        ],
    }
    state.update(overrides)
    return state


def test_market_brief_success(monkeypatch):
    fake = _FakeStepLLM(
        {
            "parsed": MarketMoveBrief(
                likely_cause="market_shift", rationale="Both movers rose together."
            ),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_market_brief_llm", lambda: fake)
    brief, errors, attempts, usage = asyncio.run(_market_brief(_market_brief_state()))
    assert brief == {
        "likely_cause": "market_shift",
        "rationale": "Both movers rose together.",
    }
    assert errors == []
    assert attempts == 1
    assert usage == [
        {
            "attempt": 1,
            "input_tokens": None,
            "output_tokens": None,
            "request_id": None,
            "outcome": "ok",
            "call": "market_brief",
        }
    ]


def test_market_brief_three_failures_returns_none(monkeypatch):
    fake = _FakeStepLLM([{"parsed": None, "parsing_error": None, "raw": None}] * 3)
    monkeypatch.setattr("src.agent.get_market_brief_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    brief, errors, attempts, usage = asyncio.run(_market_brief(_market_brief_state()))
    assert brief is None
    assert errors == ["invalid output: no structured answer"] * 3
    assert attempts == 3


def test_market_brief_logs_failure_with_run_id_and_product_id(monkeypatch, capsys):
    fake = _FakeStepLLM([{"parsed": None, "parsing_error": None, "raw": None}] * 3)
    monkeypatch.setattr("src.agent.get_market_brief_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    configure_logging()

    asyncio.run(_market_brief(_market_brief_state(run_id="r1", product_id="g4")))

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines  # llm_retry x2 + llm_failed
    assert all(line["run_id"] == "r1" for line in lines)
    assert all(line["product_id"] == "g4" for line in lines)


def test_market_brief_human_message_contains_counts_and_flagged_line(monkeypatch):
    fake = _FakeStepLLM(
        {
            "parsed": MarketMoveBrief(
                likely_cause="market_shift", rationale="Both movers rose together."
            ),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_market_brief_llm", lambda: fake)
    asyncio.run(_market_brief(_market_brief_state()))
    human_text = fake.messages[1].content
    assert (
        "Competitors that moved 30% or more in this observation: 2 of 3" in human_text
    )
    assert (
        "- Competitor 1: 74.00 -> 100.00 (+35.1%), rating 4.5 [moved 30%+]"
        in human_text
    )


def test_market_brief_records_llm_calls_row_tagged_market_brief(
    monkeypatch, _mock_staging_db
):
    conn = _mock_staging_db
    fake = _FakeStepLLM(
        {
            "parsed": MarketMoveBrief(
                likely_cause="market_shift", rationale="Both movers rose together."
            ),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_market_brief_llm", lambda: fake)
    asyncio.run(_market_brief(_market_brief_state()))
    row = conn.execute("SELECT call FROM llm_calls").fetchone()
    assert row == ("market_brief",)


# --- app.invoke, graph-level ---
def test_app_carries_recursion_limit_25_in_its_bound_config():
    assert GRAPH_RECURSION_LIMIT == 25
    assert app.config.get("recursion_limit") == GRAPH_RECURSION_LIMIT


class _LoopState(TypedDict):
    count: int


def _increment(state: _LoopState) -> dict:
    return {"count": state["count"] + 1}


def test_a_looping_graph_built_the_same_way_raises_at_the_recursion_limit():
    # Mirrors how app itself is built (graph.compile().with_config(...)):
    # proves the recursion_limit is actually enforced, not just recorded.
    loop_graph = StateGraph(_LoopState)
    loop_graph.add_node("increment", _increment)
    loop_graph.add_edge(START, "increment")
    loop_graph.add_edge("increment", "increment")
    looping_app = loop_graph.compile().with_config(
        recursion_limit=GRAPH_RECURSION_LIMIT
    )

    with pytest.raises(GraphRecursionError):
        asyncio.run(looping_app.ainvoke({"count": 0}))


def test_app_get_graph_still_works_through_the_bound_config():
    # app is a RunnableBinding wrapping the compiled graph; get_graph (and
    # any other CompiledStateGraph attribute) must still delegate through.
    assert app.get_graph() is not None


base = {
    "run_id": "r1",
    "product_id": "g4",
    "comp_ratings": [3.9, 4, 4],
    "our_rating": 4.0,
    "observed_at": "2018-09-01T10:00:00Z",
    "last_observed_mon_yr": "2018-08-01",
    "cleared_comp": None,
}


def test_app_invoke_double_trigger():
    result = asyncio.run(
        app.ainvoke(
            {
                **base,
                "comp_prices": [100, 55, 39.0],
                "prev_comp_prices": [74, 39.24, 39.24],
            }
        )
    )
    assert result["escalation_cause"] == "competitor_move"
    assert result["needs_brief"] is True


def test_app_invoke_double_trigger_brief_filled():
    result = asyncio.run(
        app.ainvoke(
            {
                **base,
                "comp_prices": [100, 55, 39.0],
                "prev_comp_prices": [74, 39.24, 39.24],
            }
        )
    )
    assert result["brief"] == {
        "likely_cause": "market_shift",
        "rationale": "Both movers rose together.",
    }
    assert result["brief_errors"] == []
    assert result["brief_attempts"] == 1


def test_app_invoke_single_trigger_no_brief():
    result = asyncio.run(
        app.ainvoke(
            {
                **base,
                "comp_prices": [100, 39.5, 39.0],
                "prev_comp_prices": [74, 39.24, 39.24],
            }
        )
    )
    assert result["brief"] is None
    assert "brief_errors" not in result


def test_app_invoke_cap_exceeded():
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 30,
    }
    result = asyncio.run(app.ainvoke(proceed))
    assert result["escalation_cause"] == "cap_exceeded"
    assert result["needs_brief"] is True
    assert "price" not in result


def test_app_invoke_cap_exceeded_brief_filled():
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 30,
    }
    result = asyncio.run(app.ainvoke(proceed))
    assert result["brief"] == {
        "recommendation": "multi_month_path",
        "rationale": "Gradual is safer.",
    }
    assert result["brief_errors"] == []
    assert result["brief_attempts"] == 1
    assert "Brief unavailable" not in result["reason"]
    assert "price" not in result


def test_app_invoke_cap_exceeded_brief_fails_reason_unavailable(monkeypatch):
    fake = _FakeStepLLM([{"parsed": None, "parsing_error": None, "raw": None}] * 3)
    monkeypatch.setattr("src.agent.get_cap_brief_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 30,
    }
    result = asyncio.run(app.ainvoke(proceed))
    assert result["reason"].endswith("Brief unavailable.")
    assert "price" not in result


# --- reason_node ---
def _priced_state(**overrides):
    state = {
        "run_id": "r1",
        "action": "proceed",
        "product_id": "g4",
        "price": 50,
        "current_price": 40,
        "target_price": 50,
        "target_label": "mid",
        "target_source": "band",
        "cleared_comp": None,
        "path": "direct",
        "dominance_clamped": False,
        "dominance_side": None,
        "bounds_clamped": False,
        "min_price": 1,
        "max_price": 1000,
    }
    state.update(overrides)
    return state


# --- apply_dominance_clamp_node ---
def test_apply_dominance_clamp_node_downward_above_lower_rated():
    state = {
        "price": 102,
        "current_price": 105,
        "our_rating": 4.0,
        "comp_details": [{"comp_price": 103, "comp_rating": 3.5}],
    }
    result = apply_dominance_clamp_node(state)
    assert round(result["price"], 2) == 103.01
    assert result["dominance_clamped"] is True
    assert result["dominance_side"] == "above_lower_rated"


def test_apply_dominance_clamp_node_upward_below_higher_rated():
    state = {
        "price": 104,
        "current_price": 100,
        "our_rating": 4.0,
        "comp_details": [{"comp_price": 102, "comp_rating": 4.5}],
    }
    result = apply_dominance_clamp_node(state)
    assert round(result["price"], 2) == 101.99
    assert result["dominance_clamped"] is True
    assert result["dominance_side"] == "below_higher_rated"


def test_apply_dominance_clamp_node_no_move():
    state = {
        "price": 100,
        "current_price": 100,
        "our_rating": 4.0,
        "comp_details": [{"comp_price": 102, "comp_rating": 4.5}],
    }
    result = apply_dominance_clamp_node(state)
    assert result["price"] == 100
    assert result["dominance_clamped"] is False
    assert result["dominance_side"] is None


def test_reason_node_held_exact_text():
    result = reason_node({"gate": "held"})
    assert (
        result["reason"]
        == "Held: an open escalation is awaiting human review; price unchanged."
    )


def test_reason_node_data_conflict_includes_stored_outcome():
    state = {
        "escalation_cause": "data_conflict",
        "conflict": {
            "stored": {
                "comp_prices": [80, 40, 35],
                "comp_ratings": [4.5, 4.0, 3.8],
                "our_rating": 4.0,
            },
            "incoming": {
                "comp_prices": [80, 41, 35],
                "comp_ratings": [4.5, 4.0, 3.8],
                "our_rating": 4.0,
            },
            "stored_outcome": "priced",
        },
    }
    result = reason_node(state)
    assert "stored outcome: priced" in result["reason"]
    assert "Escalated (medium)" in result["reason"]


def test_reason_node_competitor_move_two_triggered():
    state = {
        "escalation_cause": "competitor_move",
        "triggered": [
            {
                "index": 0,
                "comp_price_new": 100,
                "comp_price_prev": 74,
                "percent_change": 35.1,
            },
            {
                "index": 1,
                "comp_price_new": 55,
                "comp_price_prev": 39.24,
                "percent_change": 40.2,
            },
        ],
    }
    result = reason_node(state)
    assert "Escalated (high)" in result["reason"]
    assert "2 competitor(s)" in result["reason"]


def test_reason_node_cap_exceeded_negative_x_anchor():
    state = {
        "escalation_cause": "cap_exceeded",
        "target_price": 30,
        "anchor": 40,
        "x_anchor": -25.0,
    }
    result = reason_node(state)
    assert "-25.0%" in result["reason"]
    assert "±10%" in result["reason"]


def test_reason_node_cap_exceeded_brief_unavailable():
    state = {
        "escalation_cause": "cap_exceeded",
        "target_price": 30,
        "anchor": 40,
        "x_anchor": -25.0,
        "needs_brief": True,
        "brief": None,
    }
    result = reason_node(state)
    assert result["reason"].endswith("Brief unavailable.")


def test_reason_node_cap_exceeded_brief_present_no_unavailable_clause():
    state = {
        "escalation_cause": "cap_exceeded",
        "target_price": 30,
        "anchor": 40,
        "x_anchor": -25.0,
        "needs_brief": True,
        "brief": {"recommendation": "multi_month_path", "rationale": "x"},
    }
    result = reason_node(state)
    assert "Brief unavailable" not in result["reason"]


def test_reason_node_competitor_move_two_triggered_brief_unavailable():
    state = {
        "escalation_cause": "competitor_move",
        "triggered": [
            {
                "index": 0,
                "comp_price_new": 100,
                "comp_price_prev": 74,
                "percent_change": 35.1,
            },
            {
                "index": 1,
                "comp_price_new": 55,
                "comp_price_prev": 39.24,
                "percent_change": 40.2,
            },
        ],
        "needs_brief": True,
        "brief": None,
    }
    result = reason_node(state)
    assert result["reason"].endswith("Brief unavailable.")


def test_reason_node_competitor_move_one_triggered_no_unavailable_clause():
    state = {
        "escalation_cause": "competitor_move",
        "triggered": [
            {
                "index": 0,
                "comp_price_new": 100,
                "comp_price_prev": 74,
                "percent_change": 35.1,
            },
        ],
        "needs_brief": False,
        "brief": None,
    }
    result = reason_node(state)
    assert "Brief unavailable" not in result["reason"]


def test_reason_node_llm_failed_exact_text():
    state = {
        "escalation_cause": "llm_failed",
        "llm_errors": ["AccessDeniedException: denied"],
        "llm_attempts": 1,
    }
    result = reason_node(state)
    assert (
        result["reason"]
        == "Escalated (medium): step-size model failed after 1 attempt (AccessDeniedException)."
    )


def test_reason_node_budget_exceeded_exact_text():
    result = reason_node({"escalation_cause": "budget_exceeded"})
    assert result["reason"] == (
        "Escalated (medium): the run's LLM budget was reached; "
        "the step-size model was not called."
    )


def test_reason_node_unknown_escalation_cause():
    with pytest.raises(ValueError):
        reason_node({"escalation_cause": "something_else"})


def test_reason_node_unknown_target_source():
    state = _priced_state(target_source="mystery")
    with pytest.raises(ValueError):
        reason_node(state)


def test_reason_node_none_exact_text():
    result = reason_node({"action": "none"})
    assert result["reason"] == "No change: competitor moves below the 2% deadband."


def test_reason_node_band_main_sentence():
    state = _priced_state(
        target_source="band",
        price=57.5,
        current_price=39,
        target_price=57.5,
        target_label="mid",
    )
    result = reason_node(state)
    assert (
        result["reason"]
        == "Priced at 57.50: target is the mid of the competitor band (57.50)."
    )


def test_reason_node_tie_match_main_sentence():
    state = _priced_state(
        target_source="tie_match", price=40, current_price=39, target_price=40
    )
    result = reason_node(state)
    assert (
        result["reason"]
        == "Priced at 40.00: target matches an equally rated competitor at 40.00."
    )


def test_reason_node_tie_undercut_main_sentence():
    state = _priced_state(
        target_source="tie_undercut",
        price=44.99,
        current_price=44,
        target_price=44.99,
        cleared_comp={"comp_price": 45, "comp_rating": 4.5},
    )
    result = reason_node(state)
    assert (
        result["reason"]
        == "Priced at 44.99: target undercuts the cheapest higher-rated competitor at 45.00."
    )


def test_reason_node_tie_undercut_without_cleared_comp_raises():
    state = _priced_state(
        target_source="tie_undercut",
        price=44.99,
        current_price=44,
        target_price=44.99,
    )
    with pytest.raises(ValueError, match="requires cleared_comp"):
        reason_node(state)


def test_reason_node_top_premium_main_sentence():
    state = _priced_state(
        target_source="top_premium",
        price=113.10,
        current_price=100,
        target_price=113.10,
    )
    result = reason_node(state)
    assert (
        result["reason"]
        == "Priced at 113.10: target is a top-rated premium over the band high (113.10)."
    )


def test_reason_node_no_change_price_equals_current():
    state = _priced_state(
        price=39, current_price=39, target_source="band", target_price=57.5
    )
    result = reason_node(state)
    assert result["reason"] == "No change: price stays at 39.00."


def test_reason_node_llm_partial_step():
    state = _priced_state(
        path="llm",
        price=39.39,
        current_price=39,
        target_price=40,
        target_source="tie_match",
    )
    result = reason_node(state)
    assert "Partial step toward" in result["reason"]


def test_reason_node_llm_with_clamp_no_partial():
    state = _priced_state(
        path="llm",
        price=97.99,
        current_price=105,
        target_price=96,
        target_source="tie_match",
        dominance_clamped=True,
        dominance_side="below_higher_rated",
    )
    result = reason_node(state)
    assert "Partial step toward" not in result["reason"]


def test_reason_node_dominance_clamp_only():
    state = _priced_state(
        price=101.99,
        current_price=100,
        target_price=104,
        target_source="band",
        dominance_clamped=True,
        dominance_side="below_higher_rated",
        bounds_clamped=False,
        path="direct",
    )
    result = reason_node(state)
    assert "Clamped below a higher-rated competitor" in result["reason"]


def test_reason_node_ceiling_clamp():
    state = _priced_state(
        price=55,
        current_price=56,
        target_price=57.5,
        target_source="band",
        bounds_clamped=True,
        dominance_clamped=False,
        max_price=55,
        min_price=1,
    )
    result = reason_node(state)
    assert "Lowered to the ceiling" in result["reason"]


def test_reason_node_floor_overrides_dominance():
    state = _priced_state(
        price=1,
        current_price=105,
        target_price=96,
        target_source="tie_match",
        dominance_clamped=True,
        dominance_side="below_higher_rated",
        bounds_clamped=True,
        min_price=1,
        max_price=1000,
    )
    result = reason_node(state)
    assert "Raised to the floor" in result["reason"]
    assert "Floor overrode the dominance clamp" in result["reason"]
    assert "Clamped below" not in result["reason"]


def test_reason_node_dominance_clamp_above_lower_rated():
    state = _priced_state(
        price=90.01,
        current_price=88,
        target_price=90,
        target_source="band",
        dominance_clamped=True,
        dominance_side="above_lower_rated",
        bounds_clamped=False,
    )
    result = reason_node(state)
    assert "Clamped above a lower-rated competitor." in result["reason"]


def test_reason_node_ceiling_overrides_dominance():
    state = _priced_state(
        price=55,
        current_price=40,
        target_price=60,
        target_source="band",
        dominance_clamped=True,
        dominance_side="above_lower_rated",
        bounds_clamped=True,
        min_price=1,
        max_price=55,
    )
    result = reason_node(state)
    assert "Ceiling overrode the dominance clamp." in result["reason"]
    assert "Clamped" not in result["reason"]


def test_reason_node_unknown_dominance_side():
    state = _priced_state(dominance_clamped=True, dominance_side="sideways")
    with pytest.raises(ValueError):
        reason_node(state)


def test_reason_node_llm_rationale_clause():
    state = _priced_state(
        path="llm",
        price=96,
        current_price=90,
        target_price=96,
        target_source="band",
        llm_rationale="Room below the higher-rated competitor at 98.",
    )
    result = reason_node(state)
    assert result["reason"].endswith(
        "Model rationale: Room below the higher-rated competitor at 98."
    )


def test_reason_node_direct_path_no_rationale_clause():
    state = _priced_state(
        path="direct",
        price=96,
        current_price=90,
        target_price=96,
        target_source="band",
        llm_rationale="Should not appear.",
    )
    result = reason_node(state)
    assert "Model rationale" not in result["reason"]


def test_reason_node_epsilon_formatting():
    state = _priced_state(
        price=45 - 0.01,
        current_price=44,
        target_price=45 - 0.01,
        target_source="tie_undercut",
        cleared_comp={"comp_price": 45, "comp_rating": 4.5},
    )
    result = reason_node(state)
    assert "44.99" in result["reason"]


# --- reason_node, graph-level via app.invoke ---
def test_app_invoke_reason_none():
    result = asyncio.run(
        app.ainvoke(
            {
                **base,
                "comp_prices": [75, 39.5, 39.0],
                "prev_comp_prices": [74, 39.24, 39.24],
            }
        )
    )
    assert result["reason"]


def test_app_invoke_reason_single_trigger():
    result = asyncio.run(
        app.ainvoke(
            {
                **base,
                "comp_prices": [100, 39.5, 39.0],
                "prev_comp_prices": [74, 39.24, 39.24],
            }
        )
    )
    assert result["reason"]


def test_app_invoke_reason_cap_exceeded():
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 30,
    }
    result = asyncio.run(app.ainvoke(proceed))
    assert result["reason"]


def test_app_invoke_reason_direct():
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 37,
    }
    result = asyncio.run(app.ainvoke(proceed))
    assert result["reason"]


def test_app_invoke_direct_path_logs_one_node_end_per_executed_node(capsys):
    configure_logging()
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 37,
    }

    asyncio.run(app.ainvoke(proceed))

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    node_ends = [line["node"] for line in lines if line["event"] == "node_end"]
    assert node_ends == [
        "validate_input_node",
        "gate_node",
        "competitor_move_check_node",
        "pair_competitors_node",
        "analyze_position_node",
        "resolve_target_price_node",
        "check_move_size_node",
        "compute_step_node",
        "apply_dominance_clamp_node",
        "enforce_bounds_node",
        "reason_node",
        "persist_node",
    ]
    assert all(line["event"] != "node_error" for line in lines)


def test_app_invoke_reason_llm(monkeypatch):
    fake = _FakeStepLLM(
        {
            "parsed": StepDecision(step_pct=0.02, rationale="Test rationale."),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.2, 3.8],
        "our_rating": 4.3,
        "current_price": 56,
        "min_price": 1,
        "max_price": 55,
        "anchor": 56,
    }
    result = asyncio.run(app.ainvoke(proceed))
    assert result["llm_step_pct"] == 0.02
    assert "Model rationale: Test rationale." in result["reason"]


def test_app_invoke_logs_never_contain_a_price_value_or_the_system_prompt(
    monkeypatch, capsys
):
    fake = _FakeStepLLM(
        {
            "parsed": StepDecision(step_pct=0.02, rationale="Test rationale."),
            "parsing_error": None,
            "raw": None,
        }
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    configure_logging()
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.2, 3.8],
        "our_rating": 4.3,
        "current_price": 56,
        "min_price": 1,
        "max_price": 55,
        "anchor": 56,
    }

    result = asyncio.run(app.ainvoke(proceed))

    out = capsys.readouterr().out
    cleaned = []
    for line in out.splitlines():
        record = json.loads(line)
        record.pop("time", None)
        record.pop("duration_ms", None)
        cleaned.append(record)
    assert cleaned
    assert str(result["price"]) not in str(cleaned)
    assert STEP_SIZE_SYSTEM_PROMPT not in out
    assert "Test rationale." not in out


# --- llm_step_size_node: retries and failure -> escalate ---
def _llm_proceed_state(**overrides):
    state = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.2, 3.8],
        "our_rating": 4.3,
        "current_price": 56,
        "min_price": 1,
        "max_price": 100,
        "anchor": 56,
    }
    state.update(overrides)
    return state


def _step_decision_result(step_pct=0.02, rationale="ok"):
    return {
        "parsed": StepDecision(step_pct=step_pct, rationale=rationale),
        "parsing_error": None,
        "raw": None,
    }


# 1. Success on first try -> invoke called once, llm_attempts == 1, graph prices.
def test_llm_step_size_success_first_try_reaches_compute_step(monkeypatch):
    fake = _FakeStepLLM(_step_decision_result())
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    result = asyncio.run(app.ainvoke(_llm_proceed_state()))
    assert fake.call_count == 1
    assert result["llm_attempts"] == 1
    assert result["llm_step_pct"] == 0.02
    assert "price" in result


# 2. ThrottlingException x2, then success -> invoke called 3 times, priced normally.
def test_llm_step_size_throttle_twice_then_success(monkeypatch):
    fake = _FakeStepLLM(
        [
            _client_error("ThrottlingException"),
            _client_error("ThrottlingException"),
            _step_decision_result(),
        ]
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    result = asyncio.run(llm_step_size_node(_llm_state()))
    assert fake.call_count == 3
    assert result["llm_attempts"] == 3
    assert result["llm_step_pct"] == 0.02
    assert result["llm_errors"] == ["ThrottlingException: failure"] * 2


# 3. ThrottlingException x3 -> escalation_cause == llm_failed, no price in state,
#    graph routes through escalate_node/reason_node instead of compute_step.
def test_llm_step_size_throttle_three_times_escalates(monkeypatch):
    fake = _FakeStepLLM([_client_error("ThrottlingException")] * 3)
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    result = asyncio.run(app.ainvoke(_llm_proceed_state()))
    assert result["escalation_cause"] == "llm_failed"
    assert result["tier"] == "medium"
    assert "price" not in result
    assert result["reason"].startswith("Escalated")
    assert len(result["llm_errors"]) == 3


# 4. None (no parsed, no error) x3 -> counts as a failure, not a crash.
def test_llm_step_size_none_three_times_escalates(monkeypatch):
    fake = _FakeStepLLM([{"parsed": None, "parsing_error": None, "raw": None}] * 3)
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    result = asyncio.run(app.ainvoke(_llm_proceed_state()))
    assert result["escalation_cause"] == "llm_failed"
    assert result["tier"] == "medium"
    assert "price" not in result
    assert len(result["llm_errors"]) == 3


# 5. Non-retryable code -> stops after one attempt instead of retrying.
def test_llm_step_size_non_retryable_code_stops_after_one_attempt(monkeypatch):
    fake = _FakeStepLLM([_client_error("AccessDeniedException", "denied")])
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    result = asyncio.run(llm_step_size_node(_llm_state()))
    assert fake.call_count == 1
    assert result["llm_attempts"] == 1
    assert result["escalation_cause"] == "llm_failed"
    assert result["llm_errors"] == ["AccessDeniedException: denied"]


# 6. Run budget already exhausted -> step LLM never called; the graph
#    routes to escalate_node/reason_node with escalation_cause ==
#    budget_exceeded instead of proceeding to compute_step.
def test_llm_step_size_budget_exhausted_full_graph_escalates(
    monkeypatch, _mock_staging_db
):
    monkeypatch.setenv("MAX_RUN_COST_USD", "1.0")
    staging.record_llm_calls(
        _mock_staging_db,
        [
            (
                "r1",
                "g4",
                "2018-09-01T10:00:00Z",
                "step",
                1,
                1000,
                200,
                "ok",
                "req-1",
                3.0,
                15.0,
                1.0,
                "bedrock",
                "global.anthropic.claude-sonnet-4-6",
            )
        ],
    )
    fake = _FakeStepLLM(_step_decision_result())
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)

    result = asyncio.run(app.ainvoke(_llm_proceed_state()))

    assert fake.call_count == 0
    assert result["escalation_cause"] == "budget_exceeded"
    assert result["tier"] == "medium"
    assert "price" not in result
    assert result["reason"] == (
        "Escalated (medium): the run's LLM budget was reached; "
        "the step-size model was not called."
    )


# 6. Schema failure, then success -> invoke called 2 times, priced.
def test_llm_step_size_schema_failure_then_success(monkeypatch):
    fake = _FakeStepLLM(
        [
            {"parsed": None, "parsing_error": ValueError("bad"), "raw": None},
            _step_decision_result(),
        ]
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    result = asyncio.run(llm_step_size_node(_llm_state()))
    assert fake.call_count == 2
    assert result["llm_attempts"] == 2
    assert result["llm_step_pct"] == 0.02


# 7. EndpointConnectionError, then success -> invoke called 2 times, priced.
def test_llm_step_size_connection_error_then_success(monkeypatch):
    fake = _FakeStepLLM(
        [
            EndpointConnectionError(endpoint_url="https://bedrock.amazonaws.com"),
            _step_decision_result(),
        ]
    )
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    monkeypatch.setattr("src.agent.BACKOFF_SECONDS", (0, 0))
    result = asyncio.run(llm_step_size_node(_llm_state()))
    assert fake.call_count == 2
    assert result["llm_attempts"] == 2
    assert result["llm_step_pct"] == 0.02


# 8. Three failures -> sleep called exactly twice, with 1 then 2 (never after the last attempt).
def test_llm_step_size_backoff_schedule(monkeypatch):
    fake = _FakeStepLLM([_client_error("ThrottlingException")] * 3)
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)
    sleep_calls = []

    async def fake_sleep(seconds):
        sleep_calls.append(seconds)

    monkeypatch.setattr("src.agent.asyncio.sleep", fake_sleep)
    asyncio.run(llm_step_size_node(_llm_state()))
    assert sleep_calls == [1, 2]


# 9. llm_failed -> escalate sets needs_brief False, detail_pack has llm_errors and llm_attempts.
def test_escalate_node_llm_failed():
    state = {
        "escalation_cause": "llm_failed",
        "llm_errors": [
            "ThrottlingException: rate",
            "ThrottlingException: rate",
            "ServiceUnavailableException: down",
        ],
        "llm_attempts": 3,
    }
    result = asyncio.run(escalate_node(state))
    assert result["needs_brief"] is False
    assert result["detail_pack"] == {
        "llm_errors": state["llm_errors"],
        "llm_attempts": 3,
    }


# --- persist_node, graph-level via app.invoke (staging DB mocked by _mock_staging_db) ---
def test_app_invoke_persists_priced_decision_and_monthly_state(_mock_staging_db):
    conn = _mock_staging_db
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 37,
    }
    result = asyncio.run(app.ainvoke(proceed))
    outcome, price = conn.execute("SELECT outcome, price FROM decisions").fetchone()
    assert outcome == "priced"
    assert price == result["price"]
    state = conn.execute(
        "SELECT anchor_price, current_price FROM monthly_state WHERE product_id = ? AND month = ?",
        (result["product_id"], "2018-09"),
    ).fetchone()
    assert state == (37.0, result["price"])


def test_app_invoke_persists_input_hash_matches_fingerprint(_mock_staging_db):
    conn = _mock_staging_db
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 37,
    }
    asyncio.run(app.ainvoke(proceed))
    input_hash, inputs_json = conn.execute(
        "SELECT input_hash, inputs FROM decisions"
    ).fetchone()
    expected = observation_fingerprint(
        proceed["comp_prices"], proceed["comp_ratings"], proceed["our_rating"]
    )
    assert input_hash == expected
    assert json.loads(inputs_json) == {
        "comp_prices": proceed["comp_prices"],
        "comp_ratings": proceed["comp_ratings"],
        "our_rating": proceed["our_rating"],
    }


def test_app_invoke_persists_cap_exceeded_escalation(_mock_staging_db):
    conn = _mock_staging_db
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 30,
    }
    result = asyncio.run(app.ainvoke(proceed))
    outcome, price, brief_json = conn.execute(
        "SELECT outcome, price, brief FROM decisions"
    ).fetchone()
    assert outcome == "escalated"
    assert price is None
    assert json.loads(brief_json) == {
        "recommendation": "multi_month_path",
        "rationale": "Gradual is safer.",
    }
    assert staging.has_open_escalation(conn, "g4") is True
    detail_json = conn.execute(
        "SELECT detail FROM escalations WHERE product_id = ?", ("g4",)
    ).fetchone()[0]
    assert json.loads(detail_json) == result["detail_pack"]


def test_app_invoke_persists_no_change_decision(_mock_staging_db):
    conn = _mock_staging_db
    asyncio.run(
        app.ainvoke(
            {**base, "comp_prices": [101, 100, 99], "prev_comp_prices": [100, 100, 100]}
        )
    )
    outcome, price = conn.execute("SELECT outcome, price FROM decisions").fetchone()
    assert outcome == "no_change"
    assert price is None


def test_app_invoke_escalated_run_opens_escalation_priced_run_does_not(
    _mock_staging_db,
):
    conn = _mock_staging_db
    priced_proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 37,
    }
    asyncio.run(app.ainvoke(priced_proceed))
    assert staging.has_open_escalation(conn, "g4") is False

    cap_exceeded_proceed = {
        **base,
        "observed_at": "2018-09-02T10:00:00Z",
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 30,
    }
    asyncio.run(app.ainvoke(cap_exceeded_proceed))
    assert staging.has_open_escalation(conn, "g4") is True


def test_app_invoke_escalate_then_new_observation_held(_mock_staging_db):
    conn = _mock_staging_db
    escalate_proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 30,
    }
    asyncio.run(app.ainvoke(escalate_proceed))

    # A later observed_at: a distinct observation of the same product, not a
    # re-run of the same one (which the decisions UNIQUE constraint rejects).
    # With an open escalation already on this product, gate_node holds it
    # instead of letting it through to the normal pricing flow.
    held_proceed = {
        **base,
        "observed_at": "2018-09-05T10:00:00Z",
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 40,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 38,
    }
    result = asyncio.run(app.ainvoke(held_proceed))
    assert result["gate"] == "held"
    assert result["reason"].startswith("Held")

    anchor_price = conn.execute(
        "SELECT anchor_price FROM monthly_state WHERE product_id = ? AND month = ?",
        ("g4", "2018-09"),
    ).fetchone()[0]
    assert anchor_price == 30.0
    # Nothing in persist_node resolves escalations; only a human does (step 12).
    assert staging.has_open_escalation(conn, "g4") is True


# --- gate wiring, graph-level via app.invoke ---
def test_app_invoke_duplicate_resend_returns_stored_decision(_mock_staging_db):
    conn = _mock_staging_db
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 37,
    }
    asyncio.run(app.ainvoke(proceed))
    result = asyncio.run(app.ainvoke(proceed))
    assert result["gate"] == "duplicate"
    assert result["stored_decision"]["product_id"] == "g4"
    count = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
    assert count == 1


def test_app_invoke_conflict_same_key_different_comp_prices(_mock_staging_db):
    conn = _mock_staging_db
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 37,
    }
    asyncio.run(app.ainvoke(proceed))

    conflicting_proceed = {**proceed, "comp_prices": [80, 41, 35]}
    result = asyncio.run(app.ainvoke(conflicting_proceed))
    assert result["escalation_cause"] == "data_conflict"
    count = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
    assert count == 1

    status, cause, detail_json = conn.execute(
        "SELECT status, cause, detail FROM escalations WHERE product_id = ?", ("g4",)
    ).fetchone()
    assert status == "open"
    assert cause == "data_conflict"
    detail = json.loads(detail_json)
    assert "stored" in detail
    assert "incoming" in detail


def test_app_invoke_held_run_records_held_decision_and_skips_llm(
    _mock_staging_db, monkeypatch
):
    conn = _mock_staging_db
    fake = _FakeStepLLM(_step_decision_result())
    monkeypatch.setattr("src.agent.get_step_llm", lambda: fake)

    cap_exceeded_proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 30,
    }
    asyncio.run(app.ainvoke(cap_exceeded_proceed))

    held_proceed = {
        **base,
        "observed_at": "2018-09-05T10:00:00Z",
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 40,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 38,
    }
    result = asyncio.run(app.ainvoke(held_proceed))
    assert result["reason"].startswith("Held")
    assert "band" not in result
    assert "target_price" not in result

    outcome, price = conn.execute(
        "SELECT outcome, price FROM decisions WHERE observed_at = ?",
        ("2018-09-05T10:00:00Z",),
    ).fetchone()
    assert outcome == "held"
    assert price is None
    assert fake.call_count == 0

    current_price = conn.execute(
        "SELECT current_price FROM monthly_state WHERE product_id = ? AND month = ?",
        ("g4", "2018-09"),
    ).fetchone()[0]
    assert current_price == 39.0


# --- validate_input_node ---
def test_validate_input_node_valid_state():
    state = {
        "run_id": "r1",
        "product_id": "g4",
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "observed_at": "2018-09-01T10:00:00Z",
        "last_observed_mon_yr": "2018-08-01",
        "prev_comp_prices": [74, 39.24, 39.24],
    }
    result = validate_input_node(state)
    assert result == {
        "observed_date": datetime(2018, 9, 1, 10, 0, tzinfo=UTC),
        "observed_key": "2018-09-01T10:00:00Z",
    }


def test_validate_input_node_bad_our_rating_raises():
    state = {
        "run_id": "r1",
        "product_id": "g4",
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 7.5,
        "observed_at": "2018-09-01T10:00:00Z",
        "last_observed_mon_yr": "2018-08-01",
        "prev_comp_prices": [74, 39.24, 39.24],
    }
    with pytest.raises(ValueError):
        validate_input_node(state)


def test_validate_input_node_missing_run_id_raises():
    state = {
        "product_id": "g4",
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "observed_at": "2018-09-01T10:00:00Z",
        "last_observed_mon_yr": "2018-08-01",
        "prev_comp_prices": [74, 39.24, 39.24],
    }
    with pytest.raises(KeyError):
        validate_input_node(state)


def test_validate_input_node_empty_run_id_raises():
    state = {
        "run_id": "",
        "product_id": "g4",
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "observed_at": "2018-09-01T10:00:00Z",
        "last_observed_mon_yr": "2018-08-01",
        "prev_comp_prices": [74, 39.24, 39.24],
    }
    with pytest.raises(ValueError, match="run_id"):
        validate_input_node(state)


def test_validate_input_node_non_str_run_id_raises():
    state = {
        "run_id": 12345,
        "product_id": "g4",
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "observed_at": "2018-09-01T10:00:00Z",
        "last_observed_mon_yr": "2018-08-01",
        "prev_comp_prices": [74, 39.24, 39.24],
    }
    with pytest.raises(TypeError, match="run_id"):
        validate_input_node(state)


def test_validate_input_node_none_run_id_raises():
    state = {
        "run_id": None,
        "product_id": "g4",
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "observed_at": "2018-09-01T10:00:00Z",
        "last_observed_mon_yr": "2018-08-01",
        "prev_comp_prices": [74, 39.24, 39.24],
    }
    with pytest.raises(TypeError, match="run_id"):
        validate_input_node(state)


# --- pair_competitors_node ---
def test_pair_competitors_node():
    state = {
        "product_id": "g4",
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.5, 4.0, 3.8],
    }
    result = pair_competitors_node(state)
    assert result == {
        "comp_details": [
            {"comp_price": 80, "comp_rating": 4.5},
            {"comp_price": 40, "comp_rating": 4.0},
            {"comp_price": 35, "comp_rating": 3.8},
        ]
    }


# --- analyze_position_node ---
def test_analyze_position_node_rated_above_average():
    state = {
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.0, 4.0, 4.0],
        "our_rating": 4.5,
    }
    result = analyze_position_node(state)
    assert result["band"] == {"low": 35, "high": 80, "mid": 57.5}
    assert result["gap"] == pytest.approx(0.5)
    assert result["target_label"] == "high"
    assert set(result.keys()) == {"band", "gap", "target_label"}


def test_analyze_position_node_rated_at_average():
    state = {
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.0, 4.0, 4.0],
        "our_rating": 4.0,
    }
    result = analyze_position_node(state)
    assert result["band"] == {"low": 35, "high": 80, "mid": 57.5}
    assert result["gap"] == pytest.approx(0.0)
    assert result["target_label"] == "mid"
    assert set(result.keys()) == {"band", "gap", "target_label"}


def test_analyze_position_node_rated_below_average():
    state = {
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.0, 4.0, 4.0],
        "our_rating": 3.5,
    }
    result = analyze_position_node(state)
    assert result["band"] == {"low": 35, "high": 80, "mid": 57.5}
    assert result["gap"] == pytest.approx(-0.5)
    assert result["target_label"] == "low"
    assert set(result.keys()) == {"band", "gap", "target_label"}


# --- resolve_target_price_node ---
def test_resolve_target_price_node_no_tie():
    comp_details = [
        {"comp_price": 80, "comp_rating": 4.5},
        {"comp_price": 40, "comp_rating": 4.2},
        {"comp_price": 35, "comp_rating": 3.8},
    ]
    state = {
        "target_label": "mid",
        "gap": -0.16666666666666696,
        "band": {"low": 35, "high": 80, "mid": 57.5},
        "our_rating": 4.0,
        "comp_details": comp_details,
    }
    result = resolve_target_price_node(state)
    assert result == {
        "target_price": 57.5,
        "cleared_comp": None,
        "target_source": "band",
    }


def test_resolve_target_price_node_tie():
    comp_details = [
        {"comp_price": 80, "comp_rating": 4.5},
        {"comp_price": 40, "comp_rating": 4.0},
        {"comp_price": 35, "comp_rating": 3.8},
    ]
    state = {
        "target_label": "mid",
        "gap": -0.10000000000000053,
        "band": {"low": 35, "high": 80, "mid": 57.5},
        "our_rating": 4.0,
        "comp_details": comp_details,
    }
    result = resolve_target_price_node(state)
    assert result == {
        "target_price": 40,
        "cleared_comp": {"comp_price": 80, "comp_rating": 4.5},
        "target_source": "tie_match",
    }


# --- compute_step_node ---
def test_compute_step_node_direct_ignores_llm_step_pct():
    state = {
        "path": "direct",
        "current_price": 39,
        "target_price": 41,
        "anchor": 40,
        "llm_step_pct": 0.02,
    }
    result = compute_step_node(state)
    assert result == {"price": 41}


def test_compute_step_node_llm_partial_step():
    state = {
        "path": "llm",
        "current_price": 39,
        "target_price": 41,
        "anchor": 40,
        "llm_step_pct": 0.02,
    }
    result = compute_step_node(state)
    assert result["price"] == pytest.approx(39.8)


# --- enforce_bounds_node ---
def test_enforce_bounds_node_within_bounds():
    state = {"product_id": "g4", "price": 50, "min_price": 10, "max_price": 100}
    result = enforce_bounds_node(state)
    assert result == {"price": 50, "bounds_clamped": False}


def test_enforce_bounds_node_below_floor():
    state = {"product_id": "g4", "price": 5, "min_price": 10, "max_price": 100}
    result = enforce_bounds_node(state)
    assert result == {"price": 10, "bounds_clamped": True}


def test_enforce_bounds_node_above_ceiling():
    state = {"product_id": "g4", "price": 150, "min_price": 10, "max_price": 100}
    result = enforce_bounds_node(state)
    assert result == {"price": 100, "bounds_clamped": True}


def test_enforce_bounds_node_exactly_on_floor_not_clamped():
    state = {"product_id": "g4", "price": 10, "min_price": 10, "max_price": 100}
    result = enforce_bounds_node(state)
    assert result == {"price": 10, "bounds_clamped": False}


# --- no_action_node ---
def test_no_action_node_returns_empty_dict():
    assert no_action_node({"action": "none"}) == {}


# --- _llm_call_rows ---
def test_llm_call_rows_known_tokens_computes_cost():
    state = {
        "run_id": "r1",
        "product_id": "g4",
        "observed_key": "2018-09-01T10:00:00Z",
        "llm_usage": [
            {
                "call": "step",
                "attempt": 1,
                "input_tokens": 1000,
                "output_tokens": 200,
                "outcome": "ok",
                "request_id": "req-1",
            },
            {
                "call": "step",
                "attempt": 2,
                "input_tokens": 500,
                "output_tokens": 100,
                "outcome": "invalid_output",
                "request_id": "req-2",
            },
        ],
    }
    rows = _llm_call_rows(
        state, "bedrock", "global.anthropic.claude-sonnet-4-6", 3.00, 15.00
    )
    assert rows == [
        (
            "r1",
            "g4",
            "2018-09-01T10:00:00Z",
            "step",
            1,
            1000,
            200,
            "ok",
            "req-1",
            3.00,
            15.00,
            pytest.approx(0.006),
            "bedrock",
            "global.anthropic.claude-sonnet-4-6",
        ),
        (
            "r1",
            "g4",
            "2018-09-01T10:00:00Z",
            "step",
            2,
            500,
            100,
            "invalid_output",
            "req-2",
            3.00,
            15.00,
            pytest.approx(0.003),
            "bedrock",
            "global.anthropic.claude-sonnet-4-6",
        ),
    ]


def test_llm_call_rows_none_tokens_gives_none_cost():
    state = {
        "run_id": "r1",
        "product_id": "g4",
        "observed_key": "2018-09-01T10:00:00Z",
        "llm_usage": [
            {
                "call": "cap_brief",
                "attempt": 1,
                "input_tokens": None,
                "output_tokens": None,
                "outcome": "ok",
                "request_id": None,
            }
        ],
    }
    rows = _llm_call_rows(
        state, "bedrock", "global.anthropic.claude-sonnet-4-6", 3.00, 15.00
    )
    assert rows == [
        (
            "r1",
            "g4",
            "2018-09-01T10:00:00Z",
            "cap_brief",
            1,
            None,
            None,
            "ok",
            None,
            3.00,
            15.00,
            None,
            "bedrock",
            "global.anthropic.claude-sonnet-4-6",
        )
    ]


def test_llm_call_rows_no_usage_returns_empty_list():
    state = {"run_id": "r1", "product_id": "g4", "observed_key": "2018-09-01T10:00:00Z"}
    assert (
        _llm_call_rows(
            state, "bedrock", "global.anthropic.claude-sonnet-4-6", 3.00, 15.00
        )
        == []
    )


# --- persist_node, direct ---
def test_persist_node_rounding_branch_no_change(_mock_staging_db):
    conn = _mock_staging_db
    state = {
        "product_id": "g4",
        "observed_at": "2018-09-01T10:00:00Z",
        "observed_key": "2018-09-01T10:00:00Z",
        "observed_date": datetime(2018, 9, 1, 10, 0, tzinfo=UTC),
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "price": 39.004,
        "current_price": 39,
        "anchor": 39,
        "action": "proceed",
        "reason": "No change: price stays at 39.00.",
    }
    result = asyncio.run(persist_node(state))
    assert result == {}

    outcome = conn.execute(
        "SELECT outcome FROM decisions WHERE product_id = ?", ("g4",)
    ).fetchone()[0]
    assert outcome == "no_change"

    current_price = conn.execute(
        "SELECT current_price FROM monthly_state WHERE product_id = ? AND month = ?",
        ("g4", "2018-09"),
    ).fetchone()[0]
    assert current_price == 39.0

    # The direct path makes no LLM call, so there's no llm_usage in state
    # and nothing to write to llm_calls.
    llm_calls_count = conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0]
    assert llm_calls_count == 0


def test_persist_node_no_anchor_or_current_price_skips_monthly_state(_mock_staging_db):
    conn = _mock_staging_db
    state = {
        "product_id": "g4",
        "observed_at": "2018-09-01T10:00:00Z",
        "observed_key": "2018-09-01T10:00:00Z",
        "comp_prices": [100, 55, 39.0],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "escalation_cause": "competitor_move",
        "tier": "high",
        "reason": "Escalated (high): 2 competitor(s) moved 30% or more in one observation.",
        "detail_pack": {
            "triggered": [
                {
                    "index": 0,
                    "comp_price_new": 100,
                    "comp_price_prev": 74,
                    "percent_change": 35.1,
                }
            ],
            "comp_prices": [100, 55, 39.0],
            "prev_comp_prices": [74, 39.24, 39.24],
        },
    }
    result = asyncio.run(persist_node(state))
    assert result == {}

    count = conn.execute(
        "SELECT COUNT(*) FROM decisions WHERE product_id = ?", ("g4",)
    ).fetchone()[0]
    assert count == 1

    monthly_rows = conn.execute(
        "SELECT COUNT(*) FROM monthly_state WHERE product_id = ?", ("g4",)
    ).fetchone()[0]
    assert monthly_rows == 0


# persist_node does not write llm_calls: usage is persisted immediately per
# attempt, by the on_usage callback invoke_with_retries calls (see
# _usage_writer), so a decision can be recorded here with llm_usage already
# in state and still leave llm_calls untouched.
def test_persist_node_does_not_write_llm_calls_even_with_usage_in_state(
    _mock_staging_db,
):
    conn = _mock_staging_db
    state = {
        "run_id": "r1",
        "product_id": "g4",
        "observed_at": "2018-09-01T10:00:00Z",
        "observed_key": "2018-09-01T10:00:00Z",
        "observed_date": datetime(2018, 9, 1, 10, 0, tzinfo=UTC),
        "comp_prices": [80, 40, 35],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "price": 40.5,
        "current_price": 39,
        "anchor": 39,
        "action": "proceed",
        "reason": "Priced at 40.50.",
        "llm_usage": [
            {
                "call": "step",
                "attempt": 1,
                "input_tokens": 1000,
                "output_tokens": 200,
                "outcome": "ok",
                "request_id": "req-1",
            }
        ],
    }
    result = asyncio.run(persist_node(state))
    assert result == {}

    outcome = conn.execute(
        "SELECT outcome FROM decisions WHERE product_id = ?", ("g4",)
    ).fetchone()[0]
    assert outcome == "priced"
    assert conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()[0] == 0


# --- _usage_writer: builds the on_usage callback that tags each attempt's
# row with the active provider/model/prices and computes its cost ---
def test_usage_writer_writes_provider_and_model_id_for_bedrock(_mock_staging_db):
    conn = _mock_staging_db
    state = {"run_id": "r1", "product_id": "g4", "observed_key": "2018-09-01T10:00:00Z"}
    record = {
        "attempt": 1,
        "input_tokens": 1000,
        "output_tokens": 200,
        "request_id": "req-bedrock-1",
        "outcome": "ok",
    }
    asyncio.run(_usage_writer(state, "step")(record))

    row = conn.execute(
        "SELECT request_id, provider, model_id FROM llm_calls"
    ).fetchone()
    assert row == ("req-bedrock-1", "bedrock", get_settings().bedrock_model_id)


def test_usage_writer_writes_provider_and_model_id_for_anthropic(
    monkeypatch, _mock_staging_db
):
    conn = _mock_staging_db
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL_ID", "claude-test-model")
    get_settings.cache_clear()

    state = {"run_id": "r1", "product_id": "g4", "observed_key": "2018-09-01T10:00:00Z"}
    record = {
        "attempt": 1,
        "input_tokens": 1000,
        "output_tokens": 200,
        "request_id": "msg_anthropic_1",
        "outcome": "ok",
    }
    asyncio.run(_usage_writer(state, "step")(record))

    row = conn.execute(
        "SELECT request_id, provider, model_id, input_price_per_mtok, "
        "output_price_per_mtok FROM llm_calls"
    ).fetchone()
    assert row == ("msg_anthropic_1", "anthropic", "claude-test-model", 2.00, 10.00)


def test_usage_writer_invalid_output_attempt_writes_row_with_cost(_mock_staging_db):
    conn = _mock_staging_db
    state = {"run_id": "r1", "product_id": "g4", "observed_key": "2018-09-01T10:00:00Z"}
    record = {
        "attempt": 1,
        "input_tokens": 100,
        "output_tokens": 10,
        "request_id": "req-1",
        "outcome": "invalid_output",
    }
    asyncio.run(_usage_writer(state, "step")(record))

    row = conn.execute(
        "SELECT call, attempt, outcome, estimated_cost_usd FROM llm_calls"
    ).fetchone()
    assert row == ("step", 1, "invalid_output", pytest.approx(0.00045))


def test_usage_writer_none_tokens_writes_row_with_none_cost(_mock_staging_db):
    conn = _mock_staging_db
    state = {"run_id": "r1", "product_id": "g4", "observed_key": "2018-09-01T10:00:00Z"}
    record = {
        "attempt": 2,
        "input_tokens": None,
        "output_tokens": None,
        "request_id": None,
        "outcome": "invalid_output",
    }
    asyncio.run(_usage_writer(state, "step")(record))

    row = conn.execute(
        "SELECT call, attempt, outcome, estimated_cost_usd FROM llm_calls"
    ).fetchone()
    assert row == ("step", 2, "invalid_output", None)


# --- route_comp_move_check ---
def test_route_comp_move_check_trigger():
    assert route_comp_move_check({"action": "trigger"}) == "trigger"


def test_route_comp_move_check_none():
    assert route_comp_move_check({"action": "none"}) == "none"


def test_route_comp_move_check_proceed():
    assert route_comp_move_check({"action": "proceed"}) == "proceed"


def test_route_comp_move_check_unknown_raises():
    with pytest.raises(ValueError):
        route_comp_move_check({"action": "something_else"})


# --- route_check_move_size ---
def test_route_check_move_size_escalate():
    assert route_check_move_size({"path": "escalate"}) == "escalate"


def test_route_check_move_size_llm():
    assert route_check_move_size({"path": "llm"}) == "llm"


def test_route_check_move_size_direct():
    assert route_check_move_size({"path": "direct"}) == "direct"


def test_route_check_move_size_unknown_raises():
    with pytest.raises(ValueError):
        route_check_move_size({"path": "something_else"})


# --- route_llm_step_size ---
def test_route_llm_step_size_llm_failed_escalates():
    assert (
        route_llm_step_size({"escalate": True, "escalation_cause": "llm_failed"})
        == "escalate"
    )


def test_route_llm_step_size_budget_exceeded_escalates():
    assert (
        route_llm_step_size({"escalate": True, "escalation_cause": "budget_exceeded"})
        == "escalate"
    )


def test_route_llm_step_size_no_escalation_cause_computes_step():
    assert route_llm_step_size({}) == "compute_step"


def test_route_llm_step_size_other_escalation_cause_computes_step():
    assert route_llm_step_size({"escalation_cause": "cap_exceeded"}) == "compute_step"


# --- persist_node: all-or-nothing saves ---
def test_persist_crash_midway_saves_nothing_and_resend_recovers(
    _mock_staging_db, monkeypatch
):
    # A crash between saves must not leave a decision without its escalation:
    # the idempotency gate would treat a resend as already handled, and the
    # escalation would be lost silently.
    conn = _mock_staging_db
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 30,
    }

    def crash(*args, **kwargs):
        raise RuntimeError("simulated crash")

    # monkeypatch.context() restores the real function when the block ends,
    # so the resend below runs without the crash.
    with monkeypatch.context() as patch:
        patch.setattr("src.agent.staging.open_escalation", crash)
        with pytest.raises(RuntimeError, match="simulated crash"):
            asyncio.run(app.ainvoke(proceed))

    assert conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM monthly_state").fetchone()[0] == 0

    # Resending the same observation must now create the escalation.
    asyncio.run(app.ainvoke(proceed))
    assert staging.has_open_escalation(conn, "g4") is True


def test_persist_commits_held_and_conflict_paths(_mock_staging_db):
    # in_transaction is True while a write is uncommitted. Reading the row
    # back would not catch a missing commit, because the same connection
    # also sees its own uncommitted writes.
    conn = _mock_staging_db
    proceed = {
        **base,
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.0, 3.8],
        "our_rating": 4.0,
        "current_price": 39,
        "min_price": 1,
        "max_price": 1000,
        "anchor": 30,
    }

    # Main path: a normal escalation.
    asyncio.run(app.ainvoke(proceed))
    assert conn.in_transaction is False

    # Held path: a new observation while that escalation is still open.
    held = asyncio.run(app.ainvoke({**proceed, "observed_at": "2018-09-02T10:00:00Z"}))
    assert held["gate"] == "held"
    assert conn.in_transaction is False

    # Conflict path: the first observation's key with different prices.
    conflict = asyncio.run(app.ainvoke({**proceed, "comp_prices": [81, 40, 35]}))
    assert conflict["gate"] == "conflict"
    assert conn.in_transaction is False
