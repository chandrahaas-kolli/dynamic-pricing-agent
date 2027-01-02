"""
LangGraph orchestration for the dynamic pricing agent.

pricing.py holds the pure calculation functions; this file wraps them as
graph nodes and wires them together in execution order.

Flow:
    START -> validate_input -> gate -> route on gate:
        duplicate -> END (a resend; the stored decision is the answer, nothing new to persist)
        conflict  -> escalate_node (escalation_cause=data_conflict) -> reason -> persist -> END
        held      -> reason -> persist -> END (product has an open escalation; skips pricing entirely)
        proceed   -> competitor_move_check -> route on action:
            trigger -> escalate_node (escalation_cause=competitor_move) -> reason -> persist -> END
            none    -> no_action_node -> reason -> persist -> END
            proceed -> pair_competitors -> analyze_position -> resolve_target_price
                       -> check_move_size -> route on path
                          (llm is overridden to direct for tie targets):
                           escalate -> escalate_node (escalation_cause=cap_exceeded) -> reason -> persist -> END
                           llm      -> llm_step_size -> route on outcome:
                                           escalate (escalation_cause=llm_failed
                                           or budget_exceeded, when the run's
                                           LLM budget is already spent)
                                               -> escalate_node -> reason -> persist -> END
                                           compute_step -> compute_step
                                               -> apply_dominance_clamp -> enforce_bounds -> reason -> persist -> END
                           direct   -> compute_step -> apply_dominance_clamp -> enforce_bounds -> reason -> persist -> END

app is the compiled graph bound to GRAPH_RECURSION_LIMIT
(graph.compile().with_config(...)), so every call through app -- invoke,
stream, or anything else -- carries that limit automatically; no caller
passes it.
"""

import asyncio
import os
import sqlite3
from functools import lru_cache

import anthropic
from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError
from langchain_anthropic import ChatAnthropic
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from src import staging
from src.config import active_llm_config, bedrock_client_config, get_settings
from src.cost import estimate_cost_usd
from src.llm_schemas import CapExceededBrief, MarketMoveBrief, StepDecision
from src.logs import log_event, logged_node
from src.pricing import (
    apply_dominance_clamp,
    build_band,
    canonical_timestamp,
    check_move_size,
    choose_target,
    competitor_move_check,
    compute_step,
    enforce_bounds,
    months_to_reach,
    observation_fingerprint,
    pair_competitors,
    rating_gap,
    resolve_target_price,
    validate_input,
)
from src.prompts import (
    CAP_BRIEF_HUMAN_TEMPLATE,
    CAP_BRIEF_SYSTEM_PROMPT,
    MARKET_BRIEF_HUMAN_TEMPLATE,
    MARKET_BRIEF_SYSTEM_PROMPT,
    STEP_SIZE_HUMAN_TEMPLATE,
    STEP_SIZE_SYSTEM_PROMPT,
)
from src.state import PipelineState

# ---------- LLM ----------


def _build_chat_model():
    """Build the chat model for Settings' active provider (bedrock or
    anthropic), with the same max_tokens/timeouts regardless of which one --
    only the model id, client class and prices change.

    temperature=0 is NOT passed to ChatAnthropic: claude-sonnet-5-5 (the
    anthropic default model, and the whole Fable-class family) rejects any
    non-default temperature with a ValueError raised from inside .invoke()
    -- confirmed by a test that builds a real client against this model and
    calls it. Bedrock's ChatBedrockConverse keeps temperature=0 unchanged.

    Selecting anthropic without anthropic_api_key configured raises a clear
    ValueError here, at build time, rather than earlier: Settings validates
    at startup regardless of which provider a later run actually selects,
    so the key's absence only matters once something tries to build the
    anthropic client.

    max_retries=0 on ChatAnthropic: the Anthropic SDK retries 2 attempts by
    default (its own client-level policy, separate from ours), which would
    stack with invoke_with_retries' MAX_ATTEMPTS the same way botocore's own
    retries would (see bedrock_client_config); disabling it keeps
    invoke_with_retries the only retry layer for either provider. The key is
    passed explicitly from Settings, so the SDK never falls back to reading
    ANTHROPIC_API_KEY from the environment itself.
    """
    settings = get_settings()
    active = active_llm_config()
    if active.provider == "anthropic":
        # langfuse/langfuse#18978: the anthropic SDK emits its own
        # OpenTelemetry span on top of LangChain's callback-based generation
        # span, double-recording every call in Langfuse; confirmed fixed by
        # disabling the SDK's own otel instrumentation. setdefault, not
        # setenv: the SDK reads this from the environment itself, and
        # Settings loading ANTHROPIC_OPEN_TELEMETRY from .env (if ever
        # added) would never reach os.environ -- pydantic Settings keeps
        # .env values to itself -- so this must set the environment
        # variable directly; setdefault still leaves an operator's own
        # already-exported value untouched.
        os.environ.setdefault("ANTHROPIC_OPEN_TELEMETRY", "false")
        if (
            settings.anthropic_api_key is None
            or not settings.anthropic_api_key.get_secret_value()
        ):
            raise ValueError(
                "llm_provider is 'anthropic' but anthropic_api_key is not "
                "set; set ANTHROPIC_API_KEY to use the Anthropic provider."
            )
        # model/max_tokens are the field names; model_name/max_tokens_to_sample
        # are their aliases (same as timeout for default_request_timeout,
        # api_key for anthropic_api_key). Without the pydantic mypy plugin,
        # mypy's synthesized constructor only recognizes a field's alias as
        # a keyword when the field has one -- hence the alias spelling here.
        return ChatAnthropic(
            model_name=active.model_id,
            max_tokens_to_sample=settings.bedrock_max_tokens,
            # httpx2.Timeout requires either one default value or all four
            # phases set explicitly; connect/pool reuse bedrock_connect_timeout
            # (acquiring the connection), read/write reuse bedrock_read_timeout
            # (ongoing I/O once connected) -- the closest match to botocore's
            # two-knob connect/read split.
            timeout=anthropic.Timeout(
                connect=settings.bedrock_connect_timeout,
                read=settings.bedrock_read_timeout,
                write=settings.bedrock_read_timeout,
                pool=settings.bedrock_connect_timeout,
            ),
            max_retries=0,
            api_key=settings.anthropic_api_key.get_secret_value(),
            stop=None,
        )
    return ChatBedrockConverse(
        model=active.model_id,
        region_name=settings.bedrock_region,
        temperature=0,
        config=bedrock_client_config(),
        max_tokens=settings.bedrock_max_tokens,
    )


def _with_structured_output(model, schema_cls):
    """Wrap model with with_structured_output(schema_cls, include_raw=True),
    using method="json_schema" only when the active provider is anthropic.

    langchain-anthropic's default method ("function_calling") forces a tool
    call; claude-sonnet-5-5 (and the whole Fable-class family) doesn't
    support forcing tool choice, so langchain-anthropic silently falls back
    to an unforced call that raises OutputParserException if the model
    doesn't happen to call the tool anyway -- confirmed by the UserWarning
    raised from inside .invoke() against a real client in testing.
    method="json_schema" uses Claude's native structured-output feature
    instead, which has no such restriction. ChatBedrockConverse's
    with_structured_output has no method parameter at all, so the bedrock
    branch below is unchanged from before this helper existed.

    Numeric/length constraints on schema_cls's fields (gt/lt, min_length/
    max_length) are NOT sent as enforced JSON Schema constraints under
    json_schema: anthropic.transform_schema strips exclusiveMinimum/
    exclusiveMaximum/minLength/maxLength and appends them as plain text
    inside each field's description instead (confirmed by inspecting the
    output_config.format this produces for StepDecision) -- weaker than
    function_calling's tool schema, which keeps them as real constraints.
    Pydantic still enforces them locally once a response comes back:
    PydanticOutputParser.parse raises on a violation, caught by
    with_structured_output's own with_fallbacks and returned as
    parsing_error, which invoke_with_retries already treats as
    invalid_output and retries -- the same path as any other schema
    failure, unchanged by this method switch.

    include_raw=True wraps raw identically either way (RunnableMap(raw=llm)
    | parser_with_fallback, per with_structured_output's source): only the
    llm binding and output_parser vary by method, so _extract_usage's
    reliance on raw.usage_metadata/response_metadata is unaffected.
    """
    if active_llm_config().provider == "anthropic":
        return model.with_structured_output(
            schema_cls, include_raw=True, method="json_schema"
        )
    return model.with_structured_output(schema_cls, include_raw=True)


@lru_cache(maxsize=1)
def get_step_llm():
    """Return the step-size model, created on first use and reused afterwards.

    Created lazily so importing this module needs no AWS/Anthropic
    credentials, which keeps tests and CI independent of either provider.
    """
    return _with_structured_output(_build_chat_model(), StepDecision)


@lru_cache(maxsize=1)
def get_cap_brief_llm():
    """Return the cap-exceeded brief model, created on first use and reused afterwards."""
    return _with_structured_output(_build_chat_model(), CapExceededBrief)


@lru_cache(maxsize=1)
def get_market_brief_llm():
    """Return the market-move brief model, created on first use and reused afterwards."""
    return _with_structured_output(_build_chat_model(), MarketMoveBrief)


@lru_cache(maxsize=1)
def get_connection():
    """Return the staging DB connection, opened on first use and reused afterwards.

    Created lazily so importing this module never touches the filesystem,
    which keeps tests and CI independent of a staging.db on disk; tests
    patch this the same way they patch get_step_llm.
    """
    conn = sqlite3.connect(get_settings().staging_db_path)
    staging.init_db(conn)
    return conn


def build_competitors_text(our_rating, comp_details):
    """Format competitors as one line each, labelled relative to our rating."""
    lines = []
    for i, comp in enumerate(comp_details, start=1):
        if comp["comp_rating"] > our_rating:
            label = "rated higher than us"
        elif comp["comp_rating"] < our_rating:
            label = "rated lower than us"
        else:
            label = "rated the same as us"
        lines.append(
            f"- Competitor {i}: price {comp['comp_price']:.2f}, "
            f"rating {comp['comp_rating']} ({label})"
        )
    return "\n".join(lines)


# Plain-English reason for each target_source, for the escalation-brief prompts.
TARGET_REASONS = {
    "band": "the {target_label} point of the competitor price band, set by our rating position",
    "tie_match": "matches the price of a competitor rated the same as us",
    "tie_undercut": "just below the cheapest competitor rated higher than us",
    "top_premium": "a premium above the band's high end, because we are rated above every competitor",
}


def describe_target(target_source, target_label):
    """Return the plain-English reason for target_source, with target_label
    formatted into the band entry.

    The brief prompt needs plain text explaining why this target was chosen,
    not the raw internal labels (target_source, target_label).
    """
    if target_source not in TARGET_REASONS:
        raise ValueError(f"unexpected target_source: {target_source}")
    return TARGET_REASONS[target_source].format(target_label=target_label)


def build_market_move_text(
    comp_prices, prev_comp_prices, comp_ratings, percent_diff, triggered
):
    """Format competitors as one line each: previous price, new price,
    percent change, rating, and whether that competitor triggered the
    30%+ move check.

    percent_diff and triggered are read as given, not recomputed: the move
    check already decided both, and this only presents them.
    """
    triggered_indexes = {t["index"] for t in triggered}
    lines = []
    for i, (prev, new, rating) in enumerate(
        zip(prev_comp_prices, comp_prices, comp_ratings, strict=True)
    ):
        line = f"- Competitor {i + 1}: {prev:.2f} -> {new:.2f} ({percent_diff[i]:+.1f}%), rating {rating}"
        if i in triggered_indexes:
            line += " [moved 30%+]"
        lines.append(line)
    return "\n".join(lines)


# Retry policy for the step-size LLM call.
# Max calls per observation before escalating to a human. Bounds the loop.
MAX_ATTEMPTS = 3

# Seconds to wait after each failed attempt. One entry fewer than MAX_ATTEMPTS:
# no wait after the final attempt.
BACKOFF_SECONDS = (1, 2)

# Bedrock error codes that are transient and worth retrying. Allowlist on purpose:
# any code not listed (e.g. AccessDeniedException, ValidationException) is treated
# as permanent and escalates immediately instead of being retried.
RETRYABLE_CODES = {
    "ThrottlingException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
    "ModelNotReadyException",
}

# Anthropic SDK exception classes that are transient and worth retrying.
# Allowlist on purpose, same reasoning as RETRYABLE_CODES: anything not an
# instance of one of these (BadRequestError, AuthenticationError,
# PermissionDeniedError, NotFoundError, ...) is treated as permanent and
# escalates immediately. anthropic.InternalServerError alone covers every
# 5xx the SDK defines (InternalServerError itself, HTTPNotImplementedError,
# ServiceUnavailableError, GatewayTimeoutError, and OverloadedError/529 --
# all its subclasses), so one isinstance check covers "overloaded, 5xx
# server errors" as one allowlist entry. anthropic.APIConnectionError
# covers both connection errors and APITimeoutError (its subclass).
# langchain-anthropic re-raises these as its own ChatAnthropic*/Anthropic*
# wrapped subclasses (e.g. AnthropicRateLimitError(anthropic.RateLimitError,
# ModelRateLimitError)), but each wrapped class still inherits from the raw
# anthropic.* class it wraps, so isinstance checks against the raw classes
# below match correctly either way.
ANTHROPIC_RETRYABLE_EXCEPTIONS = (
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    anthropic.RequestTimeoutError,
    anthropic.APIConnectionError,
)


def _extract_usage(raw):
    """Return (input_tokens, output_tokens, request_id) from a raw AIMessage.

    Each is None when raw itself, usage_metadata, or the id is missing --
    never 0, since 0 would claim a known value. request_id comes from
    whichever provider produced raw: Bedrock nests it at
    response_metadata["ResponseMetadata"]["RequestId"]; Anthropic flattens
    it at response_metadata["id"] (its own message id, e.g. "msg_...") --
    confirmed by tracing langchain_core's _generate_with_cache, which merges
    ChatResult.llm_output (the raw Anthropic response dump, including "id")
    into the message's response_metadata. The two never collide: Bedrock's
    response_metadata has no top-level "id" key of its own.
    """
    usage = getattr(raw, "usage_metadata", None)
    input_tokens = usage.get("input_tokens") if usage else None
    output_tokens = usage.get("output_tokens") if usage else None
    response_metadata = getattr(raw, "response_metadata", None) or {}
    request_id = response_metadata.get("ResponseMetadata", {}).get(
        "RequestId"
    ) or response_metadata.get("id")
    return input_tokens, output_tokens, request_id


async def invoke_with_retries(
    llm, messages, run_id=None, product_id=None, on_usage=None
):
    """Await llm.ainvoke(messages) with retries, schema-agnostic (reusable by escalation briefs).

    Retries up to MAX_ATTEMPTS times on: a retryable ClientError code
    (RETRYABLE_CODES), a retryable anthropic SDK exception
    (ANTHROPIC_RETRYABLE_EXCEPTIONS), a connection/read-timeout error, or
    invalid output (a schema failure or a missing parsed result), backing
    off (BACKOFF_SECONDS) between attempts except after the last one. A
    non-retryable ClientError code or anthropic exception stops immediately
    instead of retrying; the two providers' errors never behave differently
    from each other beyond that classification.

    Every attempt that gets an answer (success, a schema failure, or a
    missing parsed result) adds one record to llm_usage before the error is
    recorded or the result is returned: attempt (1-based), input_tokens and
    output_tokens and request_id from the raw response (see _extract_usage),
    and outcome ("ok" or "invalid_output"). A ClientError or connection/
    timeout attempt adds no record -- there was no answer to measure.
    Records don't carry "call": only the caller knows which prompt it sent.

    on_usage is optional (default None, so existing callers are unaffected).
    It is an async callback: when given, it is awaited exactly once per
    answered attempt -- the same ones added to llm_usage ("ok" and
    "invalid_output") -- with that attempt's record, right after the record
    is built and before the loop retries or returns. An attempt that raised
    gets no call, same as it gets no llm_usage record. This function stays
    schema-agnostic and free of any database code: on_usage is how a caller
    persists one attempt's usage immediately instead of waiting for the
    whole call to finish. If on_usage raises, the exception propagates out
    of this function uncaught -- it is not caught by the retry logic above,
    so a failure to save usage is never mistaken for a retryable failure of
    the LLM call, and the attempt is never retried because of it.

    Logs one "llm_retry" (WARNING) right before each backoff sleep, and one
    "llm_failed" (ERROR) when every attempt is exhausted (or a non-retryable
    error stops it early) -- both with the attempt number and error
    code/type only, never the error message, prompt or output. run_id and
    product_id are optional (default None, so existing callers keep
    working unchanged) and are included on both lines as given, so a retry
    or failure can be traced back to the run and product that caused it.

    Returns (parsed, llm_errors, attempts, llm_usage):
    - success: (result["parsed"], llm_errors so far, attempt + 1, llm_usage)
    - failure: (None, llm_errors, len(llm_errors), llm_usage)
    """
    llm_errors = []
    llm_usage = []
    error_codes = []

    for attempt in range(MAX_ATTEMPTS):
        try:
            result = await llm.ainvoke(messages)
            raw = result.get("raw")
            input_tokens, output_tokens, request_id = _extract_usage(raw)
            record = {
                "attempt": attempt + 1,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "request_id": request_id,
            }
            # parsed can also be None with no error if the model skipped the schema entirely.
            if result["parsing_error"] is not None:
                record = {**record, "outcome": "invalid_output"}
                llm_usage.append(record)
                llm_errors.append("invalid output: failed schema validation")
                error_codes.append("invalid_output")
                if on_usage is not None:
                    await on_usage(record)
            elif result["parsed"] is None:
                record = {**record, "outcome": "invalid_output"}
                llm_usage.append(record)
                llm_errors.append("invalid output: no structured answer")
                error_codes.append("invalid_output")
                if on_usage is not None:
                    await on_usage(record)
            else:
                record = {**record, "outcome": "ok"}
                llm_usage.append(record)
                if on_usage is not None:
                    await on_usage(record)
                return result["parsed"], llm_errors, attempt + 1, llm_usage
        except ClientError as e:
            code = e.response["Error"]["Code"]
            message = e.response["Error"]["Message"]
            llm_errors.append(f"{code}: {message}")
            error_codes.append(code)
            if code not in RETRYABLE_CODES:
                break
        except (EndpointConnectionError, ReadTimeoutError) as e:
            llm_errors.append(type(e).__name__)
            error_codes.append(type(e).__name__)
        except anthropic.APIError as e:
            code = type(e).__name__
            llm_errors.append(code)
            error_codes.append(code)
            if not isinstance(e, ANTHROPIC_RETRYABLE_EXCEPTIONS):
                break

        if attempt < MAX_ATTEMPTS - 1:
            log_event(
                "llm_retry",
                level="WARNING",
                run_id=run_id,
                product_id=product_id,
                attempt=attempt + 1,
                error_code=error_codes[-1],
            )
            await asyncio.sleep(BACKOFF_SECONDS[attempt])

    log_event(
        "llm_failed",
        level="ERROR",
        run_id=run_id,
        product_id=product_id,
        attempts=len(llm_errors),
        error_codes=error_codes,
    )
    return None, llm_errors, len(llm_errors), llm_usage


def _usage_writer(state, call):
    """Return an on_usage callback (for invoke_with_retries) that writes one
    llm_calls row immediately for each answered attempt of this call
    ("step", "cap_brief" or "market_brief").

    Tags the row with the active provider's name, model_id and both prices
    (active_llm_config) -- never the bedrock_* settings directly, so a run
    made under one provider is never priced or labelled as the other.
    Reuses _llm_call_rows for the row and cost logic, wrapping the single
    record in a one-item llm_usage list; run_id, product_id and
    observed_key come from state. Writing immediately, one attempt at a
    time, is why a crash right after a paid attempt still leaves that
    attempt's cost in llm_calls instead of losing it.
    """
    active = active_llm_config()

    async def on_usage(record):
        rows = _llm_call_rows(
            {
                "run_id": state["run_id"],
                "product_id": state["product_id"],
                "observed_key": state["observed_key"],
                "llm_usage": [{**record, "call": call}],
            },
            active.provider,
            active.model_id,
            active.input_price_per_mtok,
            active.output_price_per_mtok,
        )
        staging.record_llm_calls(get_connection(), rows)

    return on_usage


async def _cap_brief(state):
    """Ask the LLM for a cap-exceeded brief (one_time_jump vs multi_month_path).

    Fills CAP_BRIEF_HUMAN_TEMPLATE from state, including the plain-English
    target reason (describe_target) and the months needed at the cap
    (months_to_reach), and delegates the call (with retries) to
    invoke_with_retries.

    Returns (brief, llm_errors, attempts, llm_usage): brief is
    parsed.model_dump() on success or None on failure. Each llm_usage record
    is tagged call="cap_brief". Never raises on a failed brief; the caller
    decides what a missing brief means. Each attempt's usage is also
    persisted immediately (see _usage_writer) as it answers, independent of
    this return value; a database error from that write is not treated as
    a failed brief -- it propagates out of this call instead.
    """
    human_text = CAP_BRIEF_HUMAN_TEMPLATE.format(
        current_price=state["current_price"],
        anchor=state["anchor"],
        target_price=state["target_price"],
        x_anchor=state["x_anchor"],
        target_reason=describe_target(state["target_source"], state["target_label"]),
        months_needed=months_to_reach(state["anchor"], state["target_price"]),
        min_price=state["min_price"],
        max_price=state["max_price"],
        our_rating=state["our_rating"],
        band_low=state["band"]["low"],
        band_mid=state["band"]["mid"],
        band_high=state["band"]["high"],
        competitors=build_competitors_text(state["our_rating"], state["comp_details"]),
    )
    messages = [
        SystemMessage(content=CAP_BRIEF_SYSTEM_PROMPT),
        HumanMessage(content=human_text),
    ]

    parsed, llm_errors, attempts, llm_usage = await invoke_with_retries(
        get_cap_brief_llm(),
        messages,
        run_id=state["run_id"],
        product_id=state["product_id"],
        on_usage=_usage_writer(state, "cap_brief"),
    )
    llm_usage = [{**record, "call": "cap_brief"} for record in llm_usage]

    return (
        (parsed.model_dump() if parsed is not None else None),
        llm_errors,
        attempts,
        llm_usage,
    )


async def _market_brief(state):
    """Ask the LLM for a market-move brief (market_shift vs data_error vs unclear).

    Fills MARKET_BRIEF_HUMAN_TEMPLATE from state, including the triggered
    and total competitor counts and the per-competitor move text
    (build_market_move_text), and delegates the call (with retries) to
    invoke_with_retries.

    Returns (brief, llm_errors, attempts, llm_usage): brief is
    parsed.model_dump() on success or None on failure. Each llm_usage record
    is tagged call="market_brief". Never raises on a failed brief; the
    caller decides what a missing brief means. Each attempt's usage is also
    persisted immediately (see _usage_writer) as it answers, independent of
    this return value; a database error from that write is not treated as
    a failed brief -- it propagates out of this call instead.
    """
    human_text = MARKET_BRIEF_HUMAN_TEMPLATE.format(
        triggered_count=len(state["triggered"]),
        total_count=len(state["comp_prices"]),
        competitors=build_market_move_text(
            state["comp_prices"],
            state["prev_comp_prices"],
            state["comp_ratings"],
            state["percent_diff"],
            state["triggered"],
        ),
    )
    messages = [
        SystemMessage(content=MARKET_BRIEF_SYSTEM_PROMPT),
        HumanMessage(content=human_text),
    ]

    parsed, llm_errors, attempts, llm_usage = await invoke_with_retries(
        get_market_brief_llm(),
        messages,
        run_id=state["run_id"],
        product_id=state["product_id"],
        on_usage=_usage_writer(state, "market_brief"),
    )
    llm_usage = [{**record, "call": "market_brief"} for record in llm_usage]

    return (
        (parsed.model_dump() if parsed is not None else None),
        llm_errors,
        attempts,
        llm_usage,
    )


# ---------- Nodes ----------
# A node reads the state and returns a dict of only the keys it changes.
# LangGraph merges that dict into the state.


def validate_input_node(state: PipelineState) -> dict:
    """Validate inputs; store the parsed UTC datetime in observed_date and
    its canonical ISO 8601 UTC string (the idempotency key) in observed_key.

    observed_at is left untouched (the raw caller string). run_id is
    checked here (non-empty string) rather than in pricing.py, since it
    identifies the run, not an observation; no node ever sets or changes it.
    """
    run_id = state["run_id"]
    if not isinstance(run_id, str):
        raise TypeError(
            f"Invalid run_id for {state['product_id']}: {run_id!r}, must be a string"
        )
    if run_id == "":
        raise ValueError(
            f"Invalid run_id for {state['product_id']}: {run_id!r}, must not be empty"
        )

    parsed = validate_input(
        state["product_id"],
        state["comp_prices"],
        state["comp_ratings"],
        state["our_rating"],
        state["observed_at"],
        state["last_observed_mon_yr"],
        state["prev_comp_prices"],
    )
    return {"observed_date": parsed, "observed_key": canonical_timestamp(parsed)}


async def gate_node(state: PipelineState) -> dict:
    """Idempotency and hold gate: decide whether this observation runs at all.

    Checks, in this order:
    1. Key (product_id, observed_key) already in decisions with the same
       input_hash -> "duplicate": a resend; return the stored decision.
    2. Key present with a different input_hash -> "conflict": the same
       moment reported with different data; escalate as data_conflict with
       both versions. Neither version is assumed wrong.
    3. No stored row but the product has an open escalation -> "held".
    4. Otherwise -> "proceed" to the normal pricing flow.

    The key lookup comes first so a resend always gets its stored answer,
    even if the product has since been held.

    async because LangGraph runs normal nodes in a separate thread under
    ainvoke, and a SQLite connection only works in the thread that opened it.
    """
    conn = get_connection()
    new_hash = observation_fingerprint(
        state["comp_prices"], state["comp_ratings"], state["our_rating"]
    )
    stored = staging.find_decision(conn, state["product_id"], state["observed_key"])
    if stored is not None:
        if stored["input_hash"] == new_hash:
            return {"gate": "duplicate", "stored_decision": stored}
        incoming = {
            "comp_prices": state["comp_prices"],
            "comp_ratings": state["comp_ratings"],
            "our_rating": state["our_rating"],
        }
        return {
            "gate": "conflict",
            "escalate": True,
            "tier": "medium",
            "escalation_cause": "data_conflict",
            "conflict": {
                "stored": stored["inputs"],
                "incoming": incoming,
                "stored_outcome": stored["outcome"],
            },
        }
    if staging.has_open_escalation(conn, state["product_id"]):
        return {"gate": "held"}
    return {"gate": "proceed"}


def competitor_move_check_node(state: PipelineState) -> dict:
    """Compare new vs previous competitor prices.

    Returns the pricing function's dict directly, since its keys vary by
    outcome: 'triggered' only on trigger, 'percent_diff' only on proceed.
    On trigger, also sets escalation_cause='competitor_move'.
    """
    result = competitor_move_check(
        state["product_id"], state["comp_prices"], state["prev_comp_prices"]
    )
    if result["action"] == "trigger":
        result["escalation_cause"] = "competitor_move"
    return result


def pair_competitors_node(state: PipelineState) -> dict:
    """Pair each competitor price with its rating. Runs only on the proceed path."""
    comp_details = pair_competitors(
        state["product_id"], state["comp_prices"], state["comp_ratings"]
    )
    return {"comp_details": comp_details}


def analyze_position_node(state: PipelineState) -> dict:
    """Build the competitor price band, compute the rating gap, and choose the target.

    Kept as one node: the three steps always run together with no branching.
    Runs only on the proceed path. Requires our_rating in the state.
    """
    band = build_band(state["comp_prices"])
    ratings_gap = rating_gap(state["our_rating"], state["comp_ratings"])
    target_label = choose_target(ratings_gap)
    return {"band": band, "gap": ratings_gap, "target_label": target_label}


def resolve_target_price_node(state: PipelineState) -> dict:
    """Set the target price and the competitor already handled, if any.

    cleared_comp is set only when we are rating-tied with a competitor and
    another is rated above us; kept for logging.
    target_source records which branch in resolve_target_price set the target.
    Runs only on the proceed path.
    """
    target_price, cleared_comp, target_source = resolve_target_price(
        state["target_label"],
        state["gap"],
        state["band"],
        state["our_rating"],
        state["comp_details"],
    )
    return {
        "target_price": target_price,
        "cleared_comp": cleared_comp,
        "target_source": target_source,
    }


def check_move_size_node(state: PipelineState) -> dict:
    """Measure the target's distance from the anchor and choose the path.

    path is 'escalate' (beyond the monthly cap), 'llm' (small move) or
    'direct' (medium move). On escalate, also sets escalate=True,
    tier='medium', and escalation_cause='cap_exceeded'. Requires anchor in
    the state.

    If path is 'llm' and target_source is 'tie_match' or 'tie_undercut',
    path is overridden to 'direct' so the price lands exactly on the tie
    target. Escalate is unchanged and takes priority over this override.
    """
    path, x_anchor = check_move_size(state["target_price"], state["anchor"])
    if path == "escalate":
        return {
            "path": path,
            "x_anchor": x_anchor,
            "escalate": True,
            "tier": "medium",
            "escalation_cause": "cap_exceeded",
        }
    if path == "llm" and state["target_source"] in ("tie_match", "tie_undercut"):
        path = "direct"
    return {"path": path, "x_anchor": x_anchor}


def run_budget_exhausted(run_id) -> bool:
    """True once this run's total LLM cost (staging.run_cost) reaches
    Settings' max_run_cost_usd.

    Each answered attempt writes its own llm_calls row immediately (the
    on_usage callback built by _usage_writer, passed to invoke_with_retries),
    so this reflects every attempt already made in this run by the time it
    is called. The check itself runs once before a call starts (step or
    brief), not between that call's own retries, so a run can overshoot the
    budget by at most one call -- up to MAX_ATTEMPTS paid attempts -- before
    the next check sees it as exhausted.
    """
    conn = get_connection()
    spent = staging.run_cost(conn, run_id)["estimated_cost_usd"]
    return spent >= get_settings().max_run_cost_usd


async def llm_step_size_node(state: PipelineState) -> dict:
    """Ask the LLM how large a step to take toward the target (llm path only).

    Sends the fixed rules (STEP_SIZE_SYSTEM_PROMPT) and this observation's
    data (STEP_SIZE_HUMAN_TEMPLATE) to the model and stores the validated
    StepDecision as llm_step_pct and llm_rationale, along with llm_attempts
    and llm_errors from any failed attempts before the eventual success
    (empty on a first-try success). llm_usage (each record tagged
    call="step") is set on both the success and failure paths below; on
    this no-call shortcut it is omitted entirely, since no attempt was made.

    If the price is already at the target, no call is made. If the run's
    LLM budget (run_budget_exhausted) is already exhausted, no call is
    made either: returns escalate=True, tier='medium',
    escalation_cause='budget_exceeded' and nothing else (no
    llm_errors/llm_attempts/llm_usage, since no attempt was made) --
    never falls back to pricing at the target directly. Otherwise the
    call (with retries) is delegated to invoke_with_retries; see its
    docstring for what it retries, what it stops on, and what it returns.
    Each attempt's usage is also persisted immediately as it answers (see
    _usage_writer), independent of the llm_usage returned below; a
    database error from that write propagates and is not treated as a
    failed step-size call.

    If every attempt fails, returns escalate=True, tier='medium',
    escalation_cause='llm_failed', llm_errors (one message per failed
    attempt), llm_attempts and llm_usage, instead of raising.
    """
    current_price = state["current_price"]
    target_price = state["target_price"]
    anchor = state["anchor"]

    if round(current_price, 2) == round(target_price, 2):
        return {}

    if run_budget_exhausted(state["run_id"]):
        log_event(
            "budget_exceeded",
            level="WARNING",
            run_id=state["run_id"],
            product_id=state["product_id"],
            call="step",
        )
        return {
            "escalate": True,
            "tier": "medium",
            "escalation_cause": "budget_exceeded",
        }

    direction = "up" if target_price > current_price else "down"
    remaining_pct = abs(target_price - current_price) / anchor
    human_text = STEP_SIZE_HUMAN_TEMPLATE.format(
        current_price=current_price,
        target_price=target_price,
        anchor=anchor,
        direction=direction,
        remaining_pct=remaining_pct,
        our_rating=state["our_rating"],
        competitors=build_competitors_text(state["our_rating"], state["comp_details"]),
    )
    messages = [
        SystemMessage(content=STEP_SIZE_SYSTEM_PROMPT),
        HumanMessage(content=human_text),
    ]

    parsed, llm_errors, attempts, llm_usage = await invoke_with_retries(
        get_step_llm(),
        messages,
        run_id=state["run_id"],
        product_id=state["product_id"],
        on_usage=_usage_writer(state, "step"),
    )
    llm_usage = [{**record, "call": "step"} for record in llm_usage]

    if parsed is None:
        return {
            "escalate": True,
            "tier": "medium",
            "escalation_cause": "llm_failed",
            "llm_errors": llm_errors,
            "llm_attempts": attempts,
            "llm_usage": llm_usage,
        }

    return {
        "llm_step_pct": parsed.step_pct,
        "llm_rationale": parsed.rationale,
        "llm_attempts": attempts,
        "llm_errors": llm_errors,
        "llm_usage": llm_usage,
    }


def compute_step_node(state: PipelineState) -> dict:
    """Move the price toward the target and store it in price.

    llm_step_pct is set only on the llm path; on the direct path it is
    missing, so .get() returns None and the price lands on the target.
    On the direct path llm_step_pct is ignored even if present.
    Requires current_price in the state.
    """
    step_pct = state.get("llm_step_pct") if state["path"] == "llm" else None
    price = compute_step(
        state["current_price"], state["target_price"], state["anchor"], step_pct
    )
    return {"price": price}


def apply_dominance_clamp_node(state: PipelineState) -> dict:
    """Push the price back on the correct side of same-direction-relevant
    competitors: below higher-rated ones moving up, above lower-rated ones
    moving down.

    direction is the sign of price minus current_price. dominance_clamped
    records whether the price changed; dominance_side records which rule
    fired ("below_higher_rated" or "above_lower_rated").
    """
    diff = state["price"] - state["current_price"]
    direction = 1 if diff > 0 else -1 if diff < 0 else 0
    clamped_price, side = apply_dominance_clamp(
        state["price"], state["our_rating"], state["comp_details"], direction
    )
    clamp_flag = clamped_price != state["price"]
    return {
        "price": clamped_price,
        "dominance_clamped": clamp_flag,
        "dominance_side": side,
    }


def enforce_bounds_node(state: PipelineState) -> dict:
    """Clamp price to the frozen floor/ceiling; bounds win over the dominance
    clamp if they conflict. bounds_clamped records whether it fired.

    Requires min_price and max_price in the state.
    """
    bounded_price = enforce_bounds(
        state["product_id"], state["price"], state["min_price"], state["max_price"]
    )
    return {
        "price": bounded_price,
        "bounds_clamped": bounded_price != state["price"],
    }


async def escalate_node(state: PipelineState) -> dict:
    """Merged escalation for competitor_move, cap_exceeded, llm_failed,
    data_conflict and budget_exceeded.

    Decides the detail_pack and whether a brief is needed by
    escalation_cause: competitor_move further by len(triggered) (2+
    simultaneous triggers -> needs_brief); cap_exceeded always needs a
    brief; llm_failed, data_conflict and budget_exceeded never do
    (llm_failed already exhausted automated options; data_conflict is for
    a human to pick a version, not to be summarized; budget_exceeded means
    the run has no LLM budget left to spend on a brief either).
    budget_exceeded's detail_pack records the configured max_run_cost_usd
    that was reached.

    When needs_brief, and the run's LLM budget (run_budget_exhausted)
    isn't already exhausted, calls the matching brief (_cap_brief for
    cap_exceeded, _market_brief for competitor_move) and adds
    brief_errors/brief_attempts to the result; a failed brief (brief None)
    never raises and never changes detail_pack. When needs_brief is False,
    or the budget is exhausted (logged as budget_exceeded; a skipped brief
    never blocks the escalation), brief stays None and
    brief_errors/brief_attempts are omitted entirely.

    The brief call's llm_usage is appended to any usage already in state
    (never overwritten) and returned under "llm_usage"; when no brief call
    is made (llm_failed, budget_exceeded, or a budget-skipped brief),
    "llm_usage" is left out of the result entirely so any usage recorded
    earlier in the run passes through the merge untouched.
    """
    cause = state.get("escalation_cause")
    if cause == "competitor_move":
        triggered = state["triggered"]
        detail_pack = {
            "triggered": triggered,
            "comp_prices": state["comp_prices"],
            "prev_comp_prices": state["prev_comp_prices"],
        }
        needs_brief = len(triggered) >= 2
    elif cause == "cap_exceeded":
        detail_pack = {
            "target_price": state["target_price"],
            "target_source": state["target_source"],
            "anchor": state["anchor"],
            "x_anchor": state["x_anchor"],
            "current_price": state["current_price"],
            "band": state["band"],
            "gap": state["gap"],
        }
        needs_brief = True
    elif cause == "llm_failed":
        detail_pack = {
            "llm_errors": state["llm_errors"],
            "llm_attempts": state["llm_attempts"],
        }
        needs_brief = False
    elif cause == "data_conflict":
        detail_pack = state["conflict"]
        needs_brief = False
    elif cause == "budget_exceeded":
        detail_pack = {"max_run_cost_usd": get_settings().max_run_cost_usd}
        needs_brief = False
    else:
        raise ValueError(f"unexpected escalation_cause: {cause}")

    result = {"detail_pack": detail_pack, "needs_brief": needs_brief, "brief": None}
    if needs_brief:
        if run_budget_exhausted(state["run_id"]):
            call = "cap_brief" if cause == "cap_exceeded" else "market_brief"
            log_event(
                "budget_exceeded",
                level="WARNING",
                run_id=state["run_id"],
                product_id=state["product_id"],
                call=call,
            )
        else:
            if cause == "cap_exceeded":
                brief, errors, attempts, usage = await _cap_brief(state)
            elif cause == "competitor_move":
                brief, errors, attempts, usage = await _market_brief(state)
            else:
                raise ValueError(
                    f"unexpected escalation_cause needing a brief: {cause}"
                )
            result.update(brief=brief, brief_errors=errors, brief_attempts=attempts)
            result["llm_usage"] = state.get("llm_usage", []) + usage
    return result


def no_action_node(state: PipelineState) -> dict:
    """Move below deadband: nothing to price; goes to reason."""
    return {}


def reason_node(state: PipelineState) -> dict:
    """Compose a deterministic, LLM-free explanation of the outcome.

    Runs on every path (held, escalated, no-change, and priced) as the
    graph's last node. Checked in order: gate == 'held' (product has an
    open escalation; pricing was skipped entirely), then escalation_cause
    (competitor_move, cap_exceeded, llm_failed, budget_exceeded or
    data_conflict escalation text, or ValueError on any other cause that
    is present), then action == 'none' (below the deadband), then the
    priced case (direct/llm paths) — which explains target_source and
    appends clauses for any partial step or clamp that fired. Invalid
    input never reaches here, since validate_input raises before any node
    runs.

    On competitor_move and cap_exceeded, appends " Brief unavailable." when
    a brief was needed but the LLM call failed (needs_brief True, brief
    None), so the human reviewer knows no automated brief is waiting.
    """
    if state.get("gate") == "held":
        return {
            "reason": "Held: an open escalation is awaiting human review; price unchanged."
        }

    cause = state.get("escalation_cause")
    if cause == "competitor_move":
        triggered = state["triggered"]
        text = f"Escalated (high): {len(triggered)} competitor(s) moved 30% or more in one observation."
        if state.get("needs_brief") and state.get("brief") is None:
            text += " Brief unavailable."
        return {"reason": text}
    elif cause == "cap_exceeded":
        target_price = state["target_price"]
        x_anchor = state["x_anchor"]
        anchor = state["anchor"]
        text = f"Escalated (medium): target {target_price:.2f} is {x_anchor:+.1f}% from anchor {anchor:.2f}, beyond the ±10% monthly cap."
        if state.get("needs_brief") and state.get("brief") is None:
            text += " Brief unavailable."
        return {"reason": text}
    elif cause == "llm_failed":
        llm_attempts = state["llm_attempts"]
        attempt_word = "attempt" if llm_attempts == 1 else "attempts"
        codes = ", ".join(error.split(":", 1)[0] for error in state["llm_errors"])
        text = f"Escalated (medium): step-size model failed after {llm_attempts} {attempt_word} ({codes})."
        return {"reason": text}
    elif cause == "budget_exceeded":
        return {
            "reason": "Escalated (medium): the run's LLM budget was reached; "
            "the step-size model was not called."
        }
    elif cause == "data_conflict":
        stored_outcome = state["conflict"]["stored_outcome"]
        text = (
            f"Escalated (medium): conflicting data for the same observation "
            f"(stored outcome: {stored_outcome}); a human must choose the correct version."
        )
        return {"reason": text}
    elif cause is not None:
        raise ValueError(f"unexpected escalation_cause: {cause}")
    elif state["action"] == "none":
        return {"reason": "No change: competitor moves below the 2% deadband."}

    price = state["price"]
    current_price = state["current_price"]
    target_price = state["target_price"]
    target_label = state["target_label"]
    target_source = state["target_source"]
    cleared_comp = state["cleared_comp"]
    path = state["path"]
    dominance_clamped = state["dominance_clamped"]
    dominance_side = state["dominance_side"]
    bounds_clamped = state["bounds_clamped"]
    min_price = state["min_price"]
    max_price = state["max_price"]

    if round(price, 2) == round(current_price, 2):
        text = f"No change: price stays at {price:.2f}."
    elif target_source == "band":
        text = f"Priced at {price:.2f}: target is the {target_label} of the competitor band ({target_price:.2f})."
    elif target_source == "tie_match":
        text = f"Priced at {price:.2f}: target matches an equally rated competitor at {target_price:.2f}."
    elif target_source == "tie_undercut":
        if cleared_comp is None:
            raise ValueError(
                f"{state['product_id']}: tie_undercut target requires cleared_comp, got None"
            )
        text = f"Priced at {price:.2f}: target undercuts the cheapest higher-rated competitor at {cleared_comp['comp_price']:.2f}."
    elif target_source == "top_premium":
        text = f"Priced at {price:.2f}: target is a top-rated premium over the band high ({target_price:.2f})."
    else:
        raise ValueError(f"unexpected target_source: {target_source}")

    clauses = []
    if (
        path == "llm"
        and round(price, 2) != round(target_price, 2)
        and not dominance_clamped
        and not bounds_clamped
    ):
        clauses.append(f"Partial step toward {target_price:.2f}.")
    if dominance_clamped and dominance_side not in (
        "below_higher_rated",
        "above_lower_rated",
    ):
        raise ValueError(f"unexpected dominance_side: {dominance_side}")
    if (
        dominance_clamped
        and not (bounds_clamped and price == min_price)
        and not (bounds_clamped and price == max_price)
    ):
        if dominance_side == "below_higher_rated":
            clauses.append("Clamped below a higher-rated competitor.")
        elif dominance_side == "above_lower_rated":
            clauses.append("Clamped above a lower-rated competitor.")
    if bounds_clamped and price == min_price:
        clauses.append(f"Raised to the floor {min_price:.2f}.")
    if bounds_clamped and price == max_price:
        clauses.append(f"Lowered to the ceiling {max_price:.2f}.")
    if dominance_clamped and bounds_clamped and price == min_price:
        clauses.append("Floor overrode the dominance clamp.")
    if dominance_clamped and bounds_clamped and price == max_price:
        clauses.append("Ceiling overrode the dominance clamp.")
    if path == "llm" and state.get("llm_rationale"):
        clauses.append(f"Model rationale: {state.get('llm_rationale')}")

    if clauses:
        text = text + " " + " ".join(clauses)
    return {"reason": text}


def _llm_call_rows(state, provider, model_id, input_price, output_price) -> list[tuple]:
    """Build one llm_calls row (staging.record_llm_calls' tuple order) per
    llm_usage record in state: run_id, product_id, observed_key, call,
    attempt, input_tokens, output_tokens, outcome, request_id, input_price,
    output_price, cost, provider, model_id.

    cost is computed from input_price/output_price -- the same two prices
    stored on the row -- so a row's cost always matches the prices it
    carries. cost is None when either token count is None (unknown stays
    unknown, never priced as 0). Pure: provider/model_id/input_price/
    output_price are all passed in, never read from settings, so this has
    no AWS/Anthropic/env dependency of its own. Called once per answered
    attempt, with a single-record llm_usage list, by the on_usage callback
    _usage_writer builds -- that callback is what ties the row to the
    active provider pairing at the moment each attempt lands, so model and
    price can never mismatch.
    """
    rows = []
    for record in state.get("llm_usage", []):
        if record["input_tokens"] is None or record["output_tokens"] is None:
            cost = None
        else:
            cost = estimate_cost_usd(
                record["input_tokens"],
                record["output_tokens"],
                input_price,
                output_price,
            )
        rows.append(
            (
                state["run_id"],
                state["product_id"],
                state["observed_key"],
                record["call"],
                record["attempt"],
                record["input_tokens"],
                record["output_tokens"],
                record["outcome"],
                record["request_id"],
                input_price,
                output_price,
                cost,
                provider,
                model_id,
            )
        )
    return rows


async def persist_node(state: PipelineState) -> dict:
    """Write this run's decision, and its monthly state if priced, to the staging DB.

    async because LangGraph runs normal nodes in a separate thread under
    ainvoke, and a SQLite connection only works in the thread that opened it.

    Checked before the usual outcome logic:
    - gate == 'conflict': the (product_id, observed_key) key is already
      taken, so no new decision row is written; only opens a new
      data_conflict escalation (detail_pack is the conflict dict).
    - gate == 'held': records a 'held' decision (price/escalation_cause/
      tier/brief all None) so the resend-detection key exists for this
      observation, but writes no monthly_state and opens no escalation
      (the existing one already covers it).

    Otherwise, outcome is 'escalated' when escalation_cause is set,
    'no_change' when action is 'none' or the priced price didn't move the
    current price, otherwise 'priced'. Runs on every path as the graph's
    last node.

    monthly_state is only written when both anchor and current_price are in
    state (the paths that reached check_move_size): anchor_price is frozen
    to state's anchor; current_price updates to the new price only when
    outcome is 'priced', otherwise it's left at current_price (no move).

    input_hash and inputs (comp_prices, comp_ratings, our_rating) are stored
    on every decision. When outcome is 'escalated', also opens a new
    escalation row for the human to resolve later (step 12), with
    detail_pack stored on it as detail.

    Does not write llm_calls: each attempt's usage is persisted immediately
    when it answers, by the on_usage callback _usage_writer builds (passed
    to invoke_with_retries from llm_step_size_node, _cap_brief and
    _market_brief). Writing immediately, one attempt at a time, means a
    crash before this node runs still leaves that attempt's cost in
    llm_calls.

    record_decision, upsert_monthly_state (when anchor and current_price
    are both in state) and open_escalation (when outcome is 'escalated')
    are grouped under one `with conn:` so they commit together, once, per
    path: a crash between them must not leave a decision persisted without
    its matching monthly state or escalation.
    """
    conn = get_connection()
    inputs = {
        "comp_prices": state["comp_prices"],
        "comp_ratings": state["comp_ratings"],
        "our_rating": state["our_rating"],
    }
    input_hash = observation_fingerprint(
        state["comp_prices"], state["comp_ratings"], state["our_rating"]
    )

    if state.get("gate") == "conflict":
        with conn:
            staging.open_escalation(
                conn, state["product_id"], "data_conflict", state["detail_pack"]
            )
        return {}

    if state.get("gate") == "held":
        with conn:
            staging.record_decision(
                conn,
                state["product_id"],
                state["observed_key"],
                "held",
                None,
                None,
                None,
                state["reason"],
                None,
                input_hash,
                inputs,
            )
        return {}

    if state.get("escalation_cause"):
        outcome = "escalated"
    elif state.get("action") == "none":
        outcome = "no_change"
    elif round(state["price"], 2) == round(state["current_price"], 2):
        outcome = "no_change"
    else:
        outcome = "priced"

    # All-or-nothing: the decision row, its monthly_state update and its
    # escalation (when outcome is 'escalated') must land together, so a
    # crash mid-persist never leaves a decision without its escalation.
    with conn:
        staging.record_decision(
            conn,
            state["product_id"],
            state["observed_key"],
            outcome,
            state.get("price"),
            state.get("escalation_cause"),
            state.get("tier"),
            state["reason"],
            state.get("brief"),
            input_hash,
            inputs,
        )

        if "anchor" in state and "current_price" in state:
            month = state["observed_date"].strftime("%Y-%m")
            current_price = (
                state["price"] if outcome == "priced" else state["current_price"]
            )
            staging.upsert_monthly_state(
                conn, state["product_id"], month, state["anchor"], current_price
            )

        if outcome == "escalated":
            staging.open_escalation(
                conn,
                state["product_id"],
                state["escalation_cause"],
                state.get("detail_pack"),
            )

    return {}


# ---------- Routing ----------


def route_gate(state: PipelineState) -> str:
    """Return the branch label for the gate set by gate_node."""
    for route in ("duplicate", "conflict", "held", "proceed"):
        if state["gate"] == route:
            return route
    raise ValueError(f"unexpected gate: {state['gate']}")


def route_comp_move_check(state: PipelineState) -> str:
    """Return the branch label for the action set by the move check."""
    for route in ("trigger", "none", "proceed"):
        if state["action"] == route:
            return route
    raise ValueError(f"unexpected action: {state['action']}")


def route_check_move_size(state: PipelineState) -> str:
    """Return the branch label for the path set by the move-size check."""
    for route in ("escalate", "llm", "direct"):
        if state["path"] == route:
            return route
    raise ValueError(f"unexpected path: {state['path']}")


def route_llm_step_size(state: PipelineState) -> str:
    """Return 'escalate' if the step-size call failed after retries or the
    run's LLM budget was exhausted (both set escalate=True), else
    'compute_step'.
    """
    outcome = "escalate" if state.get("escalate") else "compute_step"
    for route in ("escalate", "compute_step"):
        if outcome == route:
            return route
    raise ValueError(f"unexpected llm_step_size outcome: {outcome}")


# ---------- Graph wiring ----------

# The longest normal path (proceed -> llm -> escalate=False -> compute_step
# -> apply_dominance_clamp -> enforce_bounds -> reason -> persist, counting
# from validate_input through gate and the proceed branches) is 13 node
# steps, so 25 is never reached by normal operation -- it only stops an
# accidental loop in the graph wiring, within a couple of laps of it
# forming. A constant, not a Settings field: this guards a wiring bug, not
# something an operator should ever need to tune.
GRAPH_RECURSION_LIMIT = 25

graph = StateGraph(PipelineState)

graph.add_node("validate_input_node", logged_node(validate_input_node))
graph.add_node("gate_node", logged_node(gate_node))
graph.add_node("competitor_move_check_node", logged_node(competitor_move_check_node))
graph.add_node("pair_competitors_node", logged_node(pair_competitors_node))
graph.add_node("analyze_position_node", logged_node(analyze_position_node))
graph.add_node("resolve_target_price_node", logged_node(resolve_target_price_node))
graph.add_node("check_move_size_node", logged_node(check_move_size_node))
graph.add_node("llm_step_size_node", logged_node(llm_step_size_node))
graph.add_node("compute_step_node", logged_node(compute_step_node))
graph.add_node("apply_dominance_clamp_node", logged_node(apply_dominance_clamp_node))
graph.add_node("enforce_bounds_node", logged_node(enforce_bounds_node))
graph.add_node("escalate_node", logged_node(escalate_node))
graph.add_node("no_action_node", logged_node(no_action_node))
graph.add_node("reason_node", logged_node(reason_node))
graph.add_node("persist_node", logged_node(persist_node))

graph.add_edge(START, "validate_input_node")
graph.add_edge("validate_input_node", "gate_node")

# Idempotency/hold gate: a resend ends immediately, a conflict escalates,
# a held product's new observation skips straight to reason, and only a
# genuinely new observation proceeds to the normal pricing flow.
graph.add_conditional_edges(
    "gate_node",
    route_gate,
    {
        "duplicate": END,
        "conflict": "escalate_node",
        "held": "reason_node",
        "proceed": "competitor_move_check_node",
    },
)

# Move check runs before pairing: cheapest place to stop before computing anything.
graph.add_conditional_edges(
    "competitor_move_check_node",
    route_comp_move_check,
    {
        "trigger": "escalate_node",
        "none": "no_action_node",
        "proceed": "pair_competitors_node",
    },
)

# Proceed path
graph.add_edge("pair_competitors_node", "analyze_position_node")
graph.add_edge("analyze_position_node", "resolve_target_price_node")
graph.add_edge("resolve_target_price_node", "check_move_size_node")

graph.add_conditional_edges(
    "check_move_size_node",
    route_check_move_size,
    {
        "escalate": "escalate_node",
        "llm": "llm_step_size_node",
        "direct": "compute_step_node",
    },
)

graph.add_conditional_edges(
    "llm_step_size_node",
    route_llm_step_size,
    {"escalate": "escalate_node", "compute_step": "compute_step_node"},
)
graph.add_edge("compute_step_node", "apply_dominance_clamp_node")
graph.add_edge("apply_dominance_clamp_node", "enforce_bounds_node")
graph.add_edge("enforce_bounds_node", "reason_node")

# Branches into reason
graph.add_edge("escalate_node", "reason_node")
graph.add_edge("no_action_node", "reason_node")

graph.add_edge("reason_node", "persist_node")
graph.add_edge("persist_node", END)

app = graph.compile().with_config(recursion_limit=GRAPH_RECURSION_LIMIT)
