"""The provider adapter: `adapter_brain_for` builds a `Brain` that sends each turn through the
injected SDK client in raw mode, drives a streamed body to a whole turn, and turns every SDK and
transport failure into the loop's `BrainCallError`.
"""

import json
from collections.abc import AsyncIterator, Callable
from typing import Any, cast

import anthropic
import httpx2
from anthropic import AsyncAPIResponse
from anthropic.types import Message

from rexhunter.brain import boundary
from rexhunter.brain.boundary import refused_usage
from rexhunter.brain.conversation import (
    build_request_body,
    build_tools,
    project_messages,
    seed_directive,
)
from rexhunter.brain.presets import (
    HUNT_SYSTEM_PROMPT,
    HUNT_TOOL_CHOICE,
    PROMPT_CACHE,
    thinking_floor,
)
from rexhunter.brain.sse import MalformedFrame, StreamAssembler
from rexhunter.decisions import Brain, Context, Decision, ThinkingSink
from rexhunter.errors import BrainCallError, parse_retry_after
from rexhunter.events import BrainExchangeEvent, BrainParseError, UsageEvent
from rexhunter.tools import ToolRegistry

_DEFAULT_MAX_TOKENS = 1024


# The Messages API's error types and the HTTP status each stands for (W3.1, fork Z1), so an SSE
# `error` frame on a 200 stream gets the verdict its status would: "an `overloaded_error`, which
# would normally correspond to an HTTP 529 in a non-streaming context". The 11 rows of "HTTP
# errors", in the page's order. The mapping is not one-to-one on the HTTP side (the API "might also
# use" `invalid_request_error` "for other 4XX status codes", and returns `timeout_error` "with
# other status codes, such as a 500"), and "new `type` values can appear": a type with no row
# fails closed (fatal, status None) until it gets one. Read 15 Nov 2026:
#   https://platform.claude.com/docs/en/api/errors
#   https://platform.claude.com/docs/en/build-with-claude/streaming (#error-events)
STREAM_ERROR_STATUS: dict[str, int] = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "conflict_error": 409,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "timeout_error": 504,
    "overloaded_error": 529,
}


def _retryable_status(code: int) -> bool:
    """The taxonomy's rule for a status, kept in one place: a 429 or a 5xx is transient (retried
    within budget), any other status fatal. `brain_call_error` and the stream's error frame both
    apply it."""
    return code == 429 or 500 <= code < 600


def _stream_error(
    frame: dict[str, Any], data: str, *, usage: UsageEvent | None, note: str
) -> BrainCallError:
    """The verdict on a stream that carried an SSE `error` frame (W3.1, Z1): the status its type
    stands for (`STREAM_ERROR_STATUS`, None for a type with no row), retryable by the status rule,
    and the frame's own `data` text as the raw response (invariant 6). `usage` and `note` are what
    the stream reported before the frame (W3.2-U2a, `refused_usage`)."""
    error = frame.get("error")
    error_type = cast("dict[str, Any]", error).get("type") if isinstance(error, dict) else None
    status = STREAM_ERROR_STATUS.get(error_type) if isinstance(error_type, str) else None
    return BrainCallError(
        f"stream error frame: {error_type!r}{note}",
        retryable=status is not None and _retryable_status(status),
        status=status,
        raw_response=data.encode(),
        usage=usage,
    )


async def _drive_stream(lines: AsyncIterator[str], sink: ThinkingSink) -> bytes:
    """Consume a streaming Messages response: relay each thinking delta via `sink` (write-ahead,
    live — Unit 3b), assemble the blocks, and return the assembled response bytes for
    `parse_decision`. `lines` is the provider's raw SSE body, line by line (since W3.3 the adapter
    frames them with `_received_lines` from the SDK's raw-mode `iter_bytes`, keeping the bytes, with
    the framing `iter_lines` had; W2.0 to W3.2 passed `iter_lines`); a non-2xx never gets here, the
    SDK raises it as a status error first. The `data:` framing mirrors `iter_sse_events` over the
    live line iterator; the assembler (`feed`) is the shared logic. An SSE `error` frame ends the
    read and raises a BrainCallError with the verdict its type stands for and the frame's own bytes
    (W3.1, Z1), before any other check. Only a `finished` stream is returned (W3.1, T3): a body
    that ends on a frame boundary before `message_stop` raises a retryable BrainCallError, and a
    body that reached `message_stop` but is not whole raises a BrainParseError, each carrying the
    assembled bytes; so does a whole stream whose closed tool_use input does not parse as JSON
    (W3.1, P1). Each of these errors also carries the usage the stream reported before it ended
    (W3.2-U2a), for the loop to count. A malformed frame (W3.4 frames, W3.1-O1 to O4) ends the read
    as it arrives: a `data:` line that is not JSON, or an event of the wrong shape (`feed`'s
    MalformedFrame), raises a BrainParseError with the bytes and the counts so far, except a body
    that ended inside its last `data:` line before `message_stop`, which is the cut, the retryable
    BrainCallError. A transport failure while the body streams is the retryable BrainCallError too,
    carrying the counts the frames received so far reported (W3.4 reset, W3.2-U2b)."""
    assembler = StreamAssembler()
    data_buf: list[str] = []
    error_data: str | None = None  # the first SSE error frame's own `data` text (W3.1, Z1)

    def so_far() -> tuple[bytes, UsageEvent | None, str]:
        # The bytes assembled so far, and what the stream reported it spent so far (W3.2-U2a):
        # `message_start`'s counts, as updated by any `message_delta`. Every refusal carries both,
        # so the loop counts the refused 200 (it can still be billed) before its ErrorEvent;
        # `refused_usage` never raises.
        assembled = assembler.assembled()
        counted, counted_note = refused_usage(assembled["model"], assembled["usage"])
        return json.dumps(assembled).encode(), counted, counted_note

    def fold(data: str, *, last: bool = False) -> str | None:
        # One frame path for the in-loop and the final frame, so an error frame is seen on both.
        # The guard covers the parse and the fold, never the sink (W3.4 frames).
        nonlocal error_data
        try:
            event = json.loads(data)
        except ValueError as exc:
            # JSONDecodeError, and the plain ValueError for an int over `int_max_str_digits`
            # digits (W3.4-D1), so the stream path stays typed under a lowered limit too.
            part_raw, part_usage, part_note = so_far()
            if last and not assembler.ended:
                # The body ended inside its last `data:` line, before `message_stop`: a frame cut
                # on the way, the class W3.1-T retries (W3.1-O1).
                raise BrainCallError(
                    f"stream cut inside its last data line before message_stop (stop_reason="
                    f"{assembler.stop_reason!r}, open blocks {assembler.open_blocks}){part_note}",
                    retryable=True,
                    raw_response=part_raw,
                    usage=part_usage,
                ) from exc
            raise BrainParseError(
                raw=part_raw,
                detail=f"an SSE data line that is not JSON ({exc}){part_note}",
                usage=part_usage,
            ) from exc
        try:
            text = assembler.feed(event)
        except MalformedFrame as exc:
            part_raw, part_usage, part_note = so_far()
            raise BrainParseError(
                raw=part_raw, detail=f"{exc}{part_note}", usage=part_usage
            ) from exc
        if error_data is None and assembler.error_frame is not None:
            error_data = data
        return text

    try:
        async for line in lines:
            if line.startswith("data:"):
                data_buf.append(line.removeprefix("data:").strip())
            elif not line.strip():  # a blank line closes the frame
                if data_buf:
                    text = fold("".join(data_buf))
                    data_buf = []
                    if error_data is not None:
                        # Z-stop: the first error frame ends the read. Nothing after it can make
                        # the turn usable, and what follows one is undocumented; reading on would
                        # let a later transport failure replace the frame's verdict. It holds where
                        # `lines` is the live body: a transport that buffers the whole response
                        # first (the smoke harness's CapturingTransport) has finished its read
                        # before this runs.
                        break
                    if text:
                        await sink(text)  # inline await — single writer (inv 7), live (inv 1)
    except httpx2.TransportError as exc:
        # A transport failure while the body streams (a reset mid-stream, W3.2-U2b; the SDK does not
        # wrap it): the retryable BrainCallError `brain_call_error` gives it, its text unchanged,
        # now with the counts the frames received so far reported, so the loop counts the attempt
        # before its ErrorEvent (W3.4 reset, invariants 1 and 5). A frame whose closing blank line
        # never came is dropped, not folded. `raw_response` stays None (reset-1a): the bytes as
        # received are in the attempt's exchange (W3.3). A reset after `message_stop` is the same:
        # counted, then retried.
        _, usage, note = so_far()
        raise BrainCallError(
            repr(exc.__cause__ or exc) + note, retryable=True, usage=usage
        ) from exc
    if data_buf:  # a final frame not terminated by a trailing blank line
        fold("".join(data_buf), last=True)
    # The bytes and the counts the refusals below carry (`so_far`).
    raw, usage, note = so_far()
    # An SSE error frame, wherever it sat, is the call's verdict (W3.1, Z1): it explains why the
    # stream is short, so it is checked before T.
    if error_data is not None and assembler.error_frame is not None:
        raise _stream_error(assembler.error_frame, error_data, usage=usage, note=note)
    # A stream is a turn only when it is whole (W3.1, T3). The body ended before `message_stop`:
    # the connection was cut on the way, the class a reset mid-stream is, so the loop retries it
    # (unless a spend ceiling stops the run first, W3.2-C1).
    if not assembler.ended:
        raise BrainCallError(
            f"stream cut before message_stop (stop_reason={assembler.stop_reason!r}, open "
            f"blocks {assembler.open_blocks}){note}",
            retryable=True,
            raw_response=raw,
            usage=usage,
        )
    # `message_stop` arrived, so the provider sent the whole body, yet a block was left open or no
    # stop reason came: a malformed response (fatal, ADR Pillar 2 taxonomy), not a blip to retry.
    if not assembler.finished:
        raise BrainParseError(
            raw=raw,
            detail=(
                f"stream ended without a whole turn: open blocks {assembler.open_blocks}, "
                f"stop_reason={assembler.stop_reason!r}{note}"
            ),
            usage=usage,
        )
    # A whole stream whose closed tool_use input does not parse (W3.1, P1): a `max_tokens` cut can
    # end a parameter midway, or the response is malformed. Never run, never guessed at: fatal,
    # with the model's own text in `detail` (the block in `raw` keeps its start input).
    if assembler.failed_inputs:
        raise BrainParseError(
            raw=raw,
            detail=(
                f"tool_use input does not parse as JSON at content_block_stop: "
                f"{assembler.failed_inputs!r}, "
                f"stop_reason={assembler.stop_reason!r}{note}"
            ),
            usage=usage,
        )
    return raw


async def _tee(chunks: AsyncIterator[bytes], received: list[bytes]) -> AsyncIterator[bytes]:
    """Pass the stream's body through unchanged, keeping every chunk as it arrives (W3.3, S1)."""
    async for chunk in chunks:
        received.append(chunk)
        yield chunk


def _received_lines(
    chunks: AsyncIterator[bytes], received: list[bytes], *, encoding: str
) -> AsyncIterator[str]:
    """The stream's body as lines for `_drive_stream`, framed from the chunks `iter_bytes` gives,
    each kept in `received` (W3.3, fork S1): the attempt stores the body as received, not a
    re-encoded assembly. The framing is httpx2's own: a local `httpx2.Response` over the tee runs
    the same TextDecoder (the response's encoding, `errors="replace"`) and LineDecoder that the
    SDK's `iter_lines` ran before W3.3, so the lines are unchanged (pinned against `aiter_lines` at
    every chunk size in tests/test_brain_exchange.py). The local response has no Content-Encoding,
    so nothing is decoded twice: `iter_bytes` already gave the content-decoded body."""
    framer = httpx2.Response(200, content=_tee(chunks, received), default_encoding=encoding)
    return framer.aiter_lines()


def brain_call_error(
    exc: anthropic.APIStatusError | anthropic.APIConnectionError | httpx2.TransportError,
    *,
    exchange: BrainExchangeEvent | None = None,
) -> BrainCallError:
    """Translate an SDK or transport failure into the loop's provider-neutral BrainCallError (W2.0
    D1a), so the loop never sees a vendor or transport type. The verdict is the taxonomy the loop
    always applied: a transport failure before the response (an `APIConnectionError` whose cause
    is an `httpx2.TransportError`; the adapter re-raises any other cause before calling this), a
    transport error while the body streams (the SDK does not wrap those, so it arrives as a bare
    `httpx2.TransportError`, timeouts included) and a 429 / 5xx status are transient; any other
    status is fatal (`_retryable_status`, the rule an SSE error frame's status gets too, W3.1).
    The error body rides along (invariant 6). The message names the real cause, not the SDK's
    generic wrapper text, as HEAD's ErrorEvent did. The stream checks in `_drive_stream` raise
    their BrainCallError directly; this translates only what the SDK and the transport raise. A
    status response's `retry-after` header rides along too (W3.2-B2, `errors.parse_retry_after`),
    for the loop's backoff. `exchange` is the attempt's raw I/O (W3.3), passed through for the
    loop."""
    if isinstance(exc, anthropic.APIStatusError):
        code = exc.status_code
        return BrainCallError(
            repr(exc),
            retryable=_retryable_status(code),
            status=code,
            raw_response=exc.response.content,
            retry_after=parse_retry_after(exc.response.headers.get("retry-after")),
            exchange=exchange,
        )
    return BrainCallError(repr(exc.__cause__ or exc), retryable=True, exchange=exchange)


def _is_transport_failure(exc: anthropic.APIConnectionError) -> bool:
    """The SDK wraps EVERY exception raised while it sends as an APIConnectionError: a refused
    connection or a timeout, but also a bug in a transport or a body that will not decode. Only the
    first kind is a transient blip; HEAD sent the others to the loop's `<loop>` backstop."""
    return isinstance(exc.__cause__, httpx2.TransportError)


def adapter_brain_for(
    *,
    client: anthropic.AsyncAnthropic,
    model: str,
    registry: ToolRegistry,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    thinking: dict[str, Any] | None = None,
    stream: bool = False,
    system: str = HUNT_SYSTEM_PROMPT,
    seed: Callable[[str], str] = seed_directive,
    prompt_cache: bool = False,
) -> Callable[[str], Brain]:
    """A `brain_for` factory (the scheduler's seam, `scheduler.py`) backed by the Anthropic Messages
    API over the INJECTED SDK client (built by `anthropic_client`). `brain()` never opens or closes
    the client: its lifecycle belongs to whoever constructed it (the daemon/lifespan for a live
    call, a `MockTransport` in tests), the same single-owner discipline the run connections follow.

    Each turn (P5 Unit 2c): project the log into `messages` (`project_messages`, inv 2), opened by
    `seed(territory)`, and thread `system`. Both default to the sniff hunt's (`seed_directive`,
    `HUNT_SYSTEM_PROMPT`), so a caller that passes neither sends today's bytes; a board hunt passes
    the gym's (`board.tools`). `prompt_cache` adds `PROMPT_CACHE` to every request, automatic
    caching at the default 5-minute lifetime that cost.py prices, and only `select_brain_for`'s
    live branch sets it (`P5.1`), so every other caller sends the bytes it sent before.
    `thinking` defaults to the model's lowest setting, `thinking_floor(model)`
    (W2.2: `{type:"between_tools"}` on Sonnet 5.5; a model with no row raises here, before any
    request is built), 2c's thinking-off hunt (since W2.3 its echoed turn is the whole stored turn,
    e.g. text then the tool_use); `P5` Unit 3 passes `{type:"adaptive", display:"summarized"}` +
    `stream=True`. The SDK runs in RAW mode (W2.0, D9a): on the streaming path
    `with_streaming_response` hands the SSE body line by line to our assembler, which relays the
    deltas live via the `sink`; on the plain path `with_raw_response` hands over the response bytes.
    Either way the provider's own bytes cross the single boundary at `parse_decision` (invariant 3).
    SDK and transport errors become one BrainCallError the loop's `classify` sorts (429/5xx and
    transport retryable, other statuses fatal); the parsed `UsageEvent` rides onto the Decision
    (invariant 5). Since W3.3 every attempt that sent a request also reports its raw I/O (invariant
    6, fork E2): a `BrainExchangeEvent` with the body httpx2 sent and the body as received (on the
    stream path every chunk `iter_bytes` gave, framed into lines by `_received_lines`), on the
    Decision, the BrainParseError or the BrainCallError, for the loop to append. SDK and transport
    errors are translated by the clauses below; anything else (a bug in a transport, a failing sink
    write) propagates without one.
    """
    tools = build_tools(registry)  # derived once — stable across the run
    # Fail closed at factory time (W2.2): a model with no floor row raises here, before any run.
    thinking = thinking_floor(model) if thinking is None else thinking

    def brain_for(territory: str) -> Brain:
        async def brain(context: Context, sink: ThinkingSink) -> Decision:
            body = build_request_body(
                model=model,
                max_tokens=max_tokens,
                messages=project_messages(territory, context, registry, seed=seed),
                tools=tools,
                system=system,
                thinking=thinking,
                tool_choice=HUNT_TOOL_CHOICE,
                cache_control=PROMPT_CACHE if prompt_cache else None,
            )
            # The attempt's raw I/O (W3.3, invariant 6): the request httpx2 sent (fork R1) and the
            # body as received (fork S1). The stream path keeps every chunk here, so a body cut by a
            # transport failure keeps what arrived before the cut.
            received: list[bytes] = []
            sent: bytes | None = None
            status: int | None = None
            try:
                if not stream:
                    # Cast, not inferred: `**body` matches several `create` overloads, so pyright
                    # cannot pick one. Passing `stream=False` would add it to the request JSON.
                    plain = cast(
                        AsyncAPIResponse[Message],
                        await client.messages.with_raw_response.create(**body),
                    )
                    raw = await plain.read()  # the provider's bytes, as they came
                    exchange = BrainExchangeEvent(
                        raw_request=plain.http_request.content,
                        raw_response=raw,
                        status=plain.status_code,
                    )
                else:
                    async with client.messages.with_streaming_response.create(
                        **body, stream=True
                    ) as streamed:
                        sent, status = streamed.http_request.content, streamed.status_code
                        lines = _received_lines(
                            streamed.iter_bytes(),
                            received,
                            encoding=streamed.http_response.encoding or "utf-8",
                        )
                        try:
                            raw = await _drive_stream(lines, sink)
                        except (BrainParseError, BrainCallError) as exc:
                            # a stream the guard refused (W3.1): its bytes as received ride on
                            # the error; `raw` / `raw_response` keep the assembled bytes
                            exc.exchange = BrainExchangeEvent(
                                raw_request=sent, raw_response=b"".join(received), status=status
                            )
                            raise
                    exchange = BrainExchangeEvent(
                        raw_request=sent, raw_response=b"".join(received), status=status
                    )
            except anthropic.APIConnectionError as exc:
                if not _is_transport_failure(exc):
                    # Not the network: re-raise the real error for the <loop> backstop, as at HEAD
                    # (from None: the SDK's wrapper says nothing the cause does not).
                    raise (exc.__cause__ or exc) from None
                # no response arrived; the SDK error carries the request it built (W3.3, R1)
                raise brain_call_error(
                    exc, exchange=BrainExchangeEvent(raw_request=exc.request.content)
                ) from exc
            except anthropic.APIStatusError as exc:
                raise brain_call_error(
                    exc,
                    exchange=BrainExchangeEvent(
                        raw_request=exc.request.content,
                        raw_response=exc.response.content,
                        status=exc.status_code,
                    ),
                ) from exc
            except httpx2.TransportError as exc:
                # A transport failure outside the line read (closing the body): a transport blip
                # too; the attempt keeps the bytes received before it (W3.3). One during the read
                # (a reset mid-stream) is `_drive_stream`'s, counted there (W3.4 reset, W3.2-U2b).
                # The plain path never gets here: the SDK reads its body in `create`.
                exchange = None
                if sent is not None:
                    exchange = BrainExchangeEvent(
                        raw_request=sent, raw_response=b"".join(received), status=status
                    )
                raise brain_call_error(exc, exchange=exchange) from exc
            # The one boundary (invariant 3). A ToolCallDecision carries the whole turn from here
            # on both paths (W2.3), so the next call echoes it exactly as returned. The attempt's
            # exchange rides on the decision, or on the boundary's refusal (W3.3, fork E2).
            try:
                decision = boundary.parse_decision(raw)
            except BrainParseError as exc:
                exc.exchange = exchange
                raise
            decision.exchange = exchange
            return decision

        return brain

    return brain_for
