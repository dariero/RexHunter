"""The error taxonomy (ADR pillar 2): the errors a tool, a board and the provider adapter raise,
and the one reader of a `retry-after` header.

The loop sorts every failure (`loop.classify`): a timeout, a RetryableToolError and a
BrainCallError the adapter marked retryable are tried again within budget, and anything else is
fatal. These errors live apart from the loop, so a board or the provider adapter can raise one
without importing the engine.
"""

import math

from rexhunter import events


class ToolError(Exception):
    """A tool failure that carries the response it got: `raw_response` is the body the tool read
    before it failed, None when none arrived. The loop stores it on the attempt's ErrorEvent
    (invariant 6), so a board's error body is in the log, not only its status. Fatal unless it is
    a RetryableToolError (`classify`)."""

    def __init__(self, *args: object, raw_response: bytes | None = None) -> None:
        super().__init__(*args)
        self.raw_response = raw_response


class RetryableToolError(ToolError):
    """A tool failure the loop may re-try within budget (a transient blip, a 429, a 5xx).

    Tools opt INTO retry by raising this (or a subclass). The taxonomy's default is fatal: a
    plain exception is assumed not to fix itself on a second attempt. `retry_after` is the wait
    the source asked for, in seconds (a board's `retry-after` header, read by
    `parse_retry_after`); the retry waits at least that long, cut to RETRY_AFTER_CAP_S.
    """

    def __init__(
        self, *args: object, raw_response: bytes | None = None, retry_after: float | None = None
    ) -> None:
        super().__init__(*args, raw_response=raw_response)
        self.retry_after = retry_after


class FatalToolError(ToolError):
    """A tool failure no retry can fix (a 404, a body that fails the tool's own boundary), with
    the response bytes it got."""


class DriftError(FatalToolError):
    """A board body that fails the board boundary: the board's schema has drifted (`P4.1`). Fatal
    like any FatalToolError; with park on, the loop waits for a human before it closes the run."""

    def __repr__(self) -> str:
        # An ErrorEvent stores `repr(exc)` as its `error`, which the model reads as the tool's
        # result. A drift keeps the text it had as a plain FatalToolError, so the recorded logs
        # replay unchanged and the model is shown what it was shown before `P4.1`.
        return repr(FatalToolError(*self.args))


class BrainCallError(Exception):
    """A brain call failed at the provider/transport layer: the ONE provider-neutral shape (W2.0
    D1a) the adapter translates its SDK / transport errors into, so the loop never imports a vendor
    SDK. `retryable` is the adapter's verdict (a transport blip, a 429 or a 5xx is transient);
    `status` is the HTTP status, or for an SSE error frame on a 200 stream the status its type
    stands for (`adapter.STREAM_ERROR_STATUS`, None for a type with no row; W3.1), and None for a
    transport failure; `raw_response` is the provider's error body (invariant 6): the frame's own
    `data` bytes for an SSE error frame; for a stream whose body ended before `message_stop`, the
    bytes assembled from it (W3.1); None when no response arrived (a reset mid-body included).
    `usage` (W3.2-U2a) is the token count a 200 stream reported before the adapter refused it (an
    error frame, a body cut before `message_stop`, and since W3.4 a reset mid-stream, W3.2-U2b),
    when it reads cleanly: `_call_brain` appends it as a UsageEvent before the ErrorEvent, once per
    attempt. None for a status error (its body carries no count) and for a transport failure before
    the response.
    `retry_after` (W3.2-B2) is a status response's `retry-after` header in seconds, None when it
    was absent or not a finite, non-negative number of seconds; the retry waits at least that
    long, cut to RETRY_AFTER_CAP_S, 60 s (`backoff_delay`, W3.4 Cap60). `exchange` (W3.3) is the
    attempt's raw request and response (the bytes as received, a stream's partial body included),
    which `_call_brain` appends before the usage and the ErrorEvent; `raw_response` stays what it
    was. None from a brain that reports no bytes."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        status: int | None = None,
        raw_response: bytes | None = None,
        usage: events.UsageEvent | None = None,
        retry_after: float | None = None,
        exchange: events.BrainExchangeEvent | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status
        self.raw_response = raw_response
        self.usage = usage
        self.retry_after = retry_after
        self.exchange = exchange


def parse_retry_after(value: str | None) -> float | None:
    """A `retry-after` header as seconds, or None: absent, or not a finite number of seconds that
    is not negative (an HTTP-date included), the header is ignored. One reader for every source
    that sends the header: the brain's provider and a board."""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None
