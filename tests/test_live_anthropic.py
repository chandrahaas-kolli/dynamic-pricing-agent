"""Live smoke tests for the Anthropic provider: one real API call per
schema (step size, cap-exceeded brief, market-move brief), plus one real
end-to-end graph run. All marked @pytest.mark.live (applied file-wide via
pytestmark below) -- skipped by default (pytest.ini's addopts), run
explicitly with `uv run pytest -m live`.

Needs LLM_PROVIDER=anthropic and a real ANTHROPIC_API_KEY in the project's
.env: conftest.py's _force_tracing_off and _pin_llm_provider_to_bedrock
fixtures both skip for tests marked live, so Settings here loads the real
.env, not the bedrock-pinned/key-blanked test default. _require_live_settings
below checks that actually happened and fails with a clear message if not,
rather than silently making a call that was never going to authenticate.

Every input below is synthetic: made-up competitor prices and ratings for
exercising the model, never real retail data.

Prints (never the key or a Settings object, only these primitive fields):
run_id, request_id, input/output tokens, and estimated cost per call.
"""

import asyncio
import uuid
from datetime import UTC, datetime

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from src.agent import (
    app,
    build_competitors_text,
    build_market_move_text,
    describe_target,
    get_cap_brief_llm,
    get_connection,
    get_market_brief_llm,
    get_step_llm,
    invoke_with_retries,
)
from src.config import get_settings
from src.cost import estimate_cost_usd
from src.llm_schemas import CapExceededBrief, MarketMoveBrief, StepDecision
from src.pricing import months_to_reach
from src.prompts import (
    CAP_BRIEF_HUMAN_TEMPLATE,
    CAP_BRIEF_SYSTEM_PROMPT,
    MARKET_BRIEF_HUMAN_TEMPLATE,
    MARKET_BRIEF_SYSTEM_PROMPT,
    STEP_SIZE_HUMAN_TEMPLATE,
    STEP_SIZE_SYSTEM_PROMPT,
)
from src.tracing import get_trace_config, shutdown_tracing, tracing_enabled

pytestmark = pytest.mark.live


def _run_id():
    return f"live-synthetic-{uuid.uuid4().hex[:12]}"


@pytest.fixture(autouse=True)
def _require_live_settings():
    """Fail with a clear message instead of silently calling an
    unauthenticated client when the real .env isn't set up for this.
    """
    settings = get_settings()
    if settings.llm_provider != "anthropic":
        pytest.skip(
            "LLM_PROVIDER in the real .env is not 'anthropic'; live "
            "Anthropic smoke tests need LLM_PROVIDER=anthropic there."
        )
    if (
        settings.anthropic_api_key is None
        or not settings.anthropic_api_key.get_secret_value()
    ):
        pytest.fail(
            "ANTHROPIC_API_KEY did not load from .env through Settings. "
            "Live tests need a real key there -- Settings reads it only "
            "because conftest's bedrock-pinning fixtures skip for tests "
            "marked live; if this fires, that loading path is broken."
        )
    get_step_llm.cache_clear()
    get_cap_brief_llm.cache_clear()
    get_market_brief_llm.cache_clear()
    get_connection.cache_clear()
    yield
    get_step_llm.cache_clear()
    get_cap_brief_llm.cache_clear()
    get_market_brief_llm.cache_clear()
    get_connection.cache_clear()


def _assert_one_successful_attempt(parsed, errors, attempts, usage, schema_cls):
    assert isinstance(parsed, schema_cls)
    assert attempts == 1
    assert errors == []
    assert len(usage) == 1
    record = usage[0]
    assert record["outcome"] == "ok"
    assert record["input_tokens"] is not None
    assert record["input_tokens"] > 0
    assert record["output_tokens"] is not None
    assert record["output_tokens"] > 0
    assert record["request_id"] is not None
    return record


def _print_call_summary(label, run_id, record):
    settings = get_settings()
    cost = estimate_cost_usd(
        record["input_tokens"],
        record["output_tokens"],
        settings.anthropic_input_price_per_mtok,
        settings.anthropic_output_price_per_mtok,
    )
    print(
        f"[live:{label}] run_id={run_id} request_id={record['request_id']} "
        f"input_tokens={record['input_tokens']} "
        f"output_tokens={record['output_tokens']} "
        f"estimated_cost_usd={cost:.6f}"
    )
    return cost


def test_get_step_llm_live_call_returns_valid_step_decision():
    run_id = _run_id()
    human_text = STEP_SIZE_HUMAN_TEMPLATE.format(
        current_price=50.00,
        target_price=52.00,
        anchor=50.00,
        direction="up",
        remaining_pct=abs(52.00 - 50.00) / 50.00,
        our_rating=4.2,
        competitors=build_competitors_text(
            4.2,
            [
                {"comp_price": 55.00, "comp_rating": 4.5},
                {"comp_price": 48.00, "comp_rating": 3.9},
                {"comp_price": 51.00, "comp_rating": 4.0},
            ],
        ),
    )
    messages = [
        SystemMessage(content=STEP_SIZE_SYSTEM_PROMPT),
        HumanMessage(content=human_text),
    ]

    parsed, errors, attempts, usage = asyncio.run(
        invoke_with_retries(
            get_step_llm(), messages, run_id=run_id, product_id="synthetic-step"
        )
    )

    record = _assert_one_successful_attempt(
        parsed, errors, attempts, usage, StepDecision
    )
    assert 0 < parsed.step_pct < 0.05
    assert parsed.rationale
    _print_call_summary("step", run_id, record)


def test_get_cap_brief_llm_live_call_returns_valid_brief():
    run_id = _run_id()
    anchor = 50.00
    target_price = 80.00  # +60% from anchor: clearly beyond the +-10% cap
    human_text = CAP_BRIEF_HUMAN_TEMPLATE.format(
        current_price=50.00,
        anchor=anchor,
        target_price=target_price,
        x_anchor=(target_price - anchor) / anchor * 100,
        target_reason=describe_target("band", "high"),
        months_needed=months_to_reach(anchor, target_price),
        min_price=10.00,
        max_price=200.00,
        our_rating=4.2,
        band_low=60.00,
        band_mid=70.00,
        band_high=80.00,
        competitors=build_competitors_text(
            4.2,
            [
                {"comp_price": 60.00, "comp_rating": 4.0},
                {"comp_price": 85.00, "comp_rating": 4.5},
            ],
        ),
    )
    messages = [
        SystemMessage(content=CAP_BRIEF_SYSTEM_PROMPT),
        HumanMessage(content=human_text),
    ]

    parsed, errors, attempts, usage = asyncio.run(
        invoke_with_retries(
            get_cap_brief_llm(),
            messages,
            run_id=run_id,
            product_id="synthetic-cap-brief",
        )
    )

    record = _assert_one_successful_attempt(
        parsed, errors, attempts, usage, CapExceededBrief
    )
    assert parsed.recommendation in ("one_time_jump", "multi_month_path")
    assert parsed.rationale
    _print_call_summary("cap_brief", run_id, record)


def test_get_market_brief_llm_live_call_returns_valid_brief():
    run_id = _run_id()
    comp_prices = [100.00, 55.00, 48.00]
    prev_comp_prices = [74.00, 39.24, 50.00]
    comp_ratings = [4.5, 4.0, 3.8]
    percent_diff = [35.1, 40.2, -4.0]
    triggered = [
        {
            "index": 0,
            "comp_price_new": 100.00,
            "comp_price_prev": 74.00,
            "percent_change": 35.1,
        },
        {
            "index": 1,
            "comp_price_new": 55.00,
            "comp_price_prev": 39.24,
            "percent_change": 40.2,
        },
    ]
    human_text = MARKET_BRIEF_HUMAN_TEMPLATE.format(
        triggered_count=len(triggered),
        total_count=len(comp_prices),
        competitors=build_market_move_text(
            comp_prices, prev_comp_prices, comp_ratings, percent_diff, triggered
        ),
    )
    messages = [
        SystemMessage(content=MARKET_BRIEF_SYSTEM_PROMPT),
        HumanMessage(content=human_text),
    ]

    parsed, errors, attempts, usage = asyncio.run(
        invoke_with_retries(
            get_market_brief_llm(),
            messages,
            run_id=run_id,
            product_id="synthetic-market-brief",
        )
    )

    record = _assert_one_successful_attempt(
        parsed, errors, attempts, usage, MarketMoveBrief
    )
    assert parsed.likely_cause in ("market_shift", "data_error", "unclear")
    assert parsed.rationale
    _print_call_summary("market_brief", run_id, record)


def test_app_invoke_live_reaches_step_llm_and_persists_anthropic_usage(
    tmp_path, monkeypatch
):
    run_id = _run_id()
    db_path = str(tmp_path / "live-staging.db")
    monkeypatch.setenv("STAGING_DB_PATH", db_path)
    get_settings.cache_clear()
    get_connection.cache_clear()

    now = datetime.now(UTC)
    # Same current-month anchor/comp_prices combination test_agent.py's
    # _llm_proceed_state() uses: lands on the "llm" path (a small move),
    # so this run reaches the real step-size model.
    state = {
        "run_id": run_id,
        "product_id": "synthetic-e2e",
        "comp_prices": [80, 40, 35],
        "prev_comp_prices": [74, 39.24, 39.24],
        "comp_ratings": [4.5, 4.2, 3.8],
        "our_rating": 4.3,
        "observed_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_observed_mon_yr": now.strftime("%Y-%m-01"),
        "cleared_comp": None,
        "current_price": 56,
        "min_price": 1,
        "max_price": 100,
        "anchor": 56,
    }

    settings = get_settings()
    tracing_was_on = tracing_enabled(settings)
    try:
        result = asyncio.run(
            app.ainvoke(state, config=get_trace_config(run_id, state["product_id"]))
        )
    finally:
        shutdown_tracing()

    assert result["reason"]

    conn = get_connection()
    row = conn.execute(
        """
        SELECT provider, model_id, estimated_cost_usd, request_id
        FROM llm_calls
        WHERE run_id = ?
        """,
        (run_id,),
    ).fetchone()
    assert row is not None, "expected at least one llm_calls row for this run"
    provider, model_id, cost, request_id = row

    assert provider == "anthropic"
    assert model_id == "claude-sonnet-5-5"
    assert cost is not None

    print(
        f"[live:e2e] run_id={run_id} request_id={request_id} "
        f"provider={provider} model_id={model_id} estimated_cost_usd={cost:.6f} "
        f"langfuse_tracing_on={tracing_was_on}"
    )
