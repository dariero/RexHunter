"""The one boundary a provider response crosses (invariant 3): `parse_decision` turns the raw
bytes into a typed `Decision`, or refuses them with a `BrainParseError` that keeps the bytes and
the usage the call can still be billed for.
"""

import json
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from rexhunter.decisions import (
    HUNT_COMPLETE,
    NEEDS_HELP,
    Decision,
    HuntComplete,
    NeedsHelp,
    ToolCallDecision,
)
from rexhunter.events import BrainParseError, UsageEvent

TOOL_USE = "tool_use"  # the Anthropic content-block type we act on


class _ToolUseBlock(BaseModel):
    """The one content block we consume, validated strictly on the fields we read. Extra keys are
    tolerated (a provider may add fields); `input` stays an untyped object — the per-tool schema
    validates it at dispatch (`tool.validate`, the real second boundary from `P2.2`)."""

    type: str
    id: str
    name: str
    input: dict[str, Any]


class _ProviderResponse(BaseModel):
    """The Anthropic Messages-API envelope, validated for THE SHAPE WE CONSUME only. It is
    untrusted provider I/O, so — unlike our own event models (`extra="forbid"`) — the envelope is
    lenient on unmodeled fields (`id`/`model`/`role`/`usage`/…): we validate `content` is a list
    and pull the actionable `tool_use` block out of it, tolerating sibling blocks (text, thinking)
    without letting them reject the payload. Only that block is validated further; the whole
    `content` list is otherwise kept as received and stored as the turn (W2.3)."""

    model_config = ConfigDict(extra="ignore")

    stop_reason: str | None = None
    content: list[dict[str, Any]]
    model: str | None = None  # names the priced model (P5 Unit 2c cost accounting)
    usage: dict[str, Any] | None = None  # {input_tokens, output_tokens, …}; absent on hand fixtures


# The largest token count the boundary reads (W3.4 counts): a validation limit, not a spend
# ceiling, ten times Claude Sonnet 5.5's 1M-token context window. Under it one call prices at most
# $1,200 at the fallback price ($15/$75 per MTok, and $15 for a cache write or read, `cost.py`), so
# no count the reader passes can make a fold overflow.
MAX_TOKEN_COUNT = 10_000_000

# The prompt cache's two counts (`P5.1`), which the response gives apart from `input_tokens`.
_CACHE_COUNTS = ("cache_creation_input_tokens", "cache_read_input_tokens")


def _read_usage(model: object, counts: dict[str, Any]) -> UsageEvent:
    """The one reader of a response's token counts (W3.4 counts, invariant 3), for the accepted
    and the refused path alike. It reads four counts, `input_tokens`, `output_tokens`,
    `cache_creation_input_tokens` and `cache_read_input_tokens`, each under the same check: a Python
    int that is not a bool, 0 or more and at most MAX_TOKEN_COUNT. An absent count reads as 0, as
    before W3.4, and a null cache count reads as 0 (`P5.1`), while a null `input_tokens` or
    `output_tokens` still raises; any other value (a bool, a string, a float, a negative count, one
    past the bound) raises ValueError. `cache_creation` (the 5-minute and 1-hour split) and the
    other keys of `usage` are not read, because only the 5-minute lifetime is ever asked for and
    `cost.py` prices every cache write at it. A model that is not a string prices at the fallback
    (`cost.py`), the safe direction for a guard."""
    read: dict[str, int] = {}
    for key in ("input_tokens", "output_tokens", *_CACHE_COUNTS):
        value = counts.get(key, 0)
        if value is None and key in _CACHE_COUNTS:
            value = 0
        if type(value) is not int or not 0 <= value <= MAX_TOKEN_COUNT:
            raise ValueError(f"{key}={value!r} is not a token count")
        read[key] = value
    return UsageEvent(
        model=model if isinstance(model, str) else "",
        input_tokens=read["input_tokens"],
        output_tokens=read["output_tokens"],
        cache_creation_input_tokens=read["cache_creation_input_tokens"],
        cache_read_input_tokens=read["cache_read_input_tokens"],
    )


def _extract_usage(response: _ProviderResponse) -> UsageEvent | None:
    """Read the envelope's token counts into a typed `UsageEvent` (P5 Unit 2c), through the one
    reader (`_read_usage`, W3.4). None when the payload carries no `usage` (hand-authored
    fixtures): the loop then records no spend for that call. Reads the SAME validated envelope as
    the decision, not a second inv-3 crossing. Used for an accepted turn only (W3.2-U2a): a count
    that does not read raises ValueError, which `parse_decision` turns into a refusal; a refused
    turn reads its count with `refused_usage`."""
    if response.usage is None:
        return None
    return _read_usage(response.model, response.usage)


def refused_usage(model: object, usage: object) -> tuple[UsageEvent | None, str]:
    """The token count of a 200 the boundary refuses (W3.2-U2a), and a note for the error.

    Read so it never raises: the refusal must still end typed, with its bytes. Returns (None, "")
    when the response carries no count (no `usage`, or an empty one: a stream cut before its
    `message_start`), and (None, a note) when a count does not read (`_read_usage`, W3.4: one past
    MAX_TOKEN_COUNT included, so no count reaches a fold that cannot price it); that call is not
    counted, and the note says so in the ErrorEvent. The accepted path reads its count the same way
    and refuses the turn instead (`parse_decision`)."""
    if not isinstance(usage, dict) or not usage:
        return None, ""
    counts = cast("dict[str, Any]", usage)
    try:
        return _read_usage(model, counts), ""
    except ValueError:
        return None, f"; usage not counted, it does not read as a token count: {counts!r}"


def _refusal(raw: bytes, detail: str, *, model: object, usage: object) -> BrainParseError:
    """A BrainParseError for a 200 the boundary refuses, carrying its usage (W3.2-U2a)."""
    counted, note = refused_usage(model, usage)
    return BrainParseError(raw=raw, detail=detail + note, usage=counted)


def parse_decision(raw: bytes) -> Decision:
    """Raw provider bytes -> typed `Decision`, or `BrainParseError` (invariants 3 + 6). Pure: no
    clock, no randomness, no network — the same bytes always yield the same decision. The parsed
    `UsageEvent` (token cost, P5 Unit 2c) rides onto the Decision so the loop can fold spend from
    the log (invariant 5) without a second crossing of the raw bytes. A `ToolCallDecision` also
    carries the whole turn (W2.3, D7): the validated envelope's `content` array, every block in
    order, as JSON bytes, which the loop stores on the ToolCallEvent for the next call's echo. Both
    paths come through here, so the plain and the streaming turn are stored the same way. A turn
    is acted on only when it stopped for its tool call (W3.1, fork S1): any other `stop_reason`,
    `None` included, is a BrainParseError, so a turn that stopped for another reason (a
    `max_tokens` cut, a refusal, a stream cut before its `message_delta`) is never dispatched or
    stored. A refused turn can still be billed (W3.2-U2a): every BrainParseError raised once the
    envelope validates carries the envelope's usage (`_refusal`), which the loop counts before the
    ErrorEvent, the safe direction for a guard; the accepted turn's usage is read last, so a
    refusal never fails on its count."""
    try:
        response = _ProviderResponse.model_validate_json(raw)
    except ValidationError as exc:
        raise BrainParseError(raw=raw, detail=str(exc)) from exc

    # Act only on a turn that stopped for its tool call (W3.1, S1). The canonical loop runs tools
    # "while `stop_reason == "tool_use"`" and exits on any other stop reason, and a `max_tokens`
    # cut can leave an incomplete tool use that needs a retry with a higher `max_tokens`. A turn
    # whose tool use is whole but which stopped on `max_tokens` after it is declined too: the
    # thinking docs' continue rule for it (a `tool_result` for each `tool_use`) is fork S2, not
    # taken. Read 15 Nov 2026:
    #   https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works
    #   https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
    #   https://platform.claude.com/docs/en/build-with-claude/thinking (progress updates)
    # `None` too: "The `stop_reason` field is part of every successful Messages API response", and
    # a stream sets it in `message_delta`, so a stream cut before that frame carries none. Checked
    # before the usage is read, so such a turn ends here whatever its usage holds.
    # Every refusal from here on is a 200 that can still be billed (W3.2-U2a): it carries the
    # envelope's usage, read by `refused_usage`, which never raises, so the loop counts it first.
    if response.stop_reason != TOOL_USE:
        raise _refusal(
            raw,
            (
                f"stop_reason={response.stop_reason!r}: the loop acts only on a turn that "
                "stopped for its tool call"
            ),
            model=response.model,
            usage=response.usage,
        )

    # Exactly one actionable block. We count `tool_use`-typed blocks only, so a `thinking` (or
    # other) sibling doesn't count against the total — zero means nothing to act on, more than one
    # is ambiguous for a one-tool-per-iteration loop; neither is a silent first-wins.
    tool_use_blocks = [b for b in response.content if b.get("type") == TOOL_USE]
    if len(tool_use_blocks) != 1:
        raise _refusal(
            raw,
            (
                f"expected exactly one tool_use block, found {len(tool_use_blocks)}: the loop acts "
                "on one native tool call per iteration, never on free text or a batch"
            ),
            model=response.model,
            usage=response.usage,
        )
    try:
        block = _ToolUseBlock.model_validate(tool_use_blocks[0])
    except ValidationError as exc:
        raise _refusal(raw, str(exc), model=response.model, usage=response.usage) from exc

    # Reserved names are terminal decisions (they have no registry handler, so this parser is
    # their only boundary — hence `catch` IS validated here, unlike regular-tool args).
    decision: Decision
    if block.name == HUNT_COMPLETE:
        try:
            decision = HuntComplete.model_validate(block.input)
        except ValidationError as exc:
            raise _refusal(raw, str(exc), model=response.model, usage=response.usage) from exc
    elif block.name == NEEDS_HELP:
        decision = NeedsHelp()
    else:
        decision = ToolCallDecision(
            tool=block.name,
            args=block.input,
            tool_use_id=block.id,
            # The whole turn, from the SAME validated envelope (not a second crossing of `raw`):
            # every block, in order, with every key the provider sent. Parsed JSON is what the API
            # compares, so re-serialising it here keeps the turn exactly as returned.
            assistant_content=json.dumps(response.content).encode(),
        )
    # Every Decision carries the call's cost (None for a no-usage payload), read only once the turn
    # is accepted, through the one reader (W3.4 counts): a count that does not read refuses the
    # turn with its bytes and writes no UsageEvent (W3.1-O5, W3.2-RV1b), never the `<loop>`
    # catch-all. The adapter attaches the exchange (W3.3).
    try:
        decision.usage = _extract_usage(response)
    except ValueError as exc:
        raise BrainParseError(
            raw=raw,
            detail=f"usage not counted, it does not read as a token count: {response.usage!r}",
        ) from exc
    return decision
