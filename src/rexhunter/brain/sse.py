"""A streamed response, read by hand: `iter_sse_events` parses a recorded SSE body, and
`StreamAssembler` folds the live events into the response shape `parse_decision` reads.
"""

import json
from collections.abc import Iterator
from typing import Any, cast

from rexhunter.brain.boundary import TOOL_USE

# ── The streaming transport (Unit 3a): hand-rolled SSE, fed the SDK's raw stream since W2.0 ────
# The API streams its response as SSE events. We assemble them into the SAME `_ProviderResponse`
# shape parse_decision consumes — no vendor SDK (ADR §What point 1), and the raw signed thinking
# block stays in hand (invariants 3 + 6), which the SDK's typed-delta layer would hide. (W2.0 kept
# this assembler and puts only the transport on the SDK, raw mode: the D9 probe confirmed the typed
# layer re-serialises the signed block.) P3's own outbound SSE parser is this same protocol inbound;
# the system is an SSE relay end to end.


def iter_sse_events(raw: bytes) -> Iterator[dict[str, Any]]:
    """Parse an Anthropic SSE response body into its `data:` JSON events (offline, pure).

    Frames are blank-line separated; the `event:` label is ignored (the payload's own `type` is
    authoritative), and comment/keep-alive lines and trailing blank frames fold to nothing. LLM
    output is untrusted (invariant 3): a `data:` line that is not valid JSON raises here, at the
    boundary, never leaking downstream.
    """
    for frame in raw.split(b"\n\n"):
        data = b"".join(
            line.removeprefix(b"data:").strip()
            for line in frame.splitlines()
            if line.startswith(b"data:")
        )
        if data:
            yield json.loads(data)


class MalformedFrame(Exception):
    """An SSE event of the wrong shape (W3.1-O2 to O4, W3.4 frames-1a): not a JSON object, a block
    event without its `index`, `content_block` or `delta`, or a value of the wrong type in those or
    in `message`, `delta` or `usage`. Raised by `StreamAssembler.feed`; `_drive_stream` turns it
    into a BrainParseError with the bytes assembled so far. Its message names the field and the
    value's type, never the value."""


def _object_field(
    container: dict[str, Any], key: str, *, owner: str, required: bool = True
) -> dict[str, Any]:
    """`container[key]` as an object (W3.4 frames-1a). An absent key raises MalformedFrame when
    `required`, and otherwise reads as `{}`, as before W3.4; a present value that is not an object
    raises MalformedFrame."""
    if key not in container:
        if required:
            raise MalformedFrame(f"{owner} without {key!r}")
        return {}
    value = container[key]
    if not isinstance(value, dict):
        raise MalformedFrame(f"{owner} whose {key!r} is not an object (a {type(value).__name__})")
    return cast("dict[str, Any]", value)


def _index_field(event: dict[str, Any], *, owner: str) -> int:
    """A block event's `index` (W3.4 frames-1a): a Python int that is not a bool, never coerced
    (`int()` read "1", 1.0 and True before W3.4)."""
    if "index" not in event:
        raise MalformedFrame(f"{owner} without 'index'")
    value = event["index"]
    if type(value) is not int:
        raise MalformedFrame(f"{owner} whose 'index' is not an int (a {type(value).__name__})")
    return value


class StreamAssembler:
    """Fold the SSE event stream into an assembled Messages-API response (the `_ProviderResponse`
    shape parse_decision consumes). Stateful + incremental so the live path can relay thinking
    deltas as they arrive; pure and offline-testable by feeding fixture events.

    Display streams, execution waits (ADR §What point 5): a `tool_use` block's `input` is parsed
    from its accumulated `input_json_delta` only at `content_block_stop`; until then its start
    `input` (`{}`) stands. A partial stream is un-dispatchable because `_drive_stream` hands a turn
    on only when the stream is `finished` (W3.1, fork T3): every started block got its
    `content_block_stop`, a `message_delta` carried a stop reason, and `message_stop` arrived.
    """

    def __init__(self) -> None:
        self._blocks: dict[int, dict[str, Any]] = {}
        self._json_buf: dict[int, str] = {}
        self._model: str | None = None
        self._stop_reason: str | None = None
        self._usage: dict[str, Any] = {}
        self._stopped: set[int] = set()  # the block indexes that got their content_block_stop
        self._message_stopped = False  # message_stop arrived (W3.1)
        self._failed_inputs: dict[int, str] = {}  # tool_use input that was not JSON (W3.1)
        self._error_frame: dict[str, Any] | None = None  # the first SSE `error` event (W3.1)
        self.complete = False  # True once message_stop / a stop_reason has arrived

    def feed(self, event: object) -> str | None:
        """Fold one SSE event. Returns the thinking-delta text to relay (the caller appends it
        write-ahead then broadcasts, invariant 1), or None for every other event. An event of the
        wrong shape raises MalformedFrame (W3.4 frames-1a, W3.1-O2 to O4): one that is not a JSON
        object; a block event without its `index`, `content_block` or `delta`; an `index` that is
        not an int; a `content_block`, `delta`, `message` or `usage` that is not an object. An
        absent `message`, message_delta `delta` or `usage` reads as before W3.4 (nothing), and an
        unknown event type or field, or a delta or stop for an index never started, is ignored."""
        if not isinstance(event, dict):
            raise MalformedFrame(
                f"an SSE event that is not a JSON object (a {type(event).__name__})"
            )
        frame = cast("dict[str, Any]", event)
        etype = frame.get("type")
        if etype == "message_start":
            owner = "a 'message_start' event"
            message = _object_field(frame, "message", owner=owner, required=False)
            self._model = message.get("model")
            # input_tokens (+ an initial output count)
            usage = _object_field(message, "usage", owner=f"{owner}'s message", required=False)
            self._usage.update(usage)
        elif etype == "content_block_start":
            owner = "a 'content_block_start' event"
            index = _index_field(frame, owner=owner)
            self._blocks[index] = dict(_object_field(frame, "content_block", owner=owner))
        elif etype == "content_block_delta":
            owner = "a 'content_block_delta' event"
            index = _index_field(frame, owner=owner)
            return self._apply_delta(index, _object_field(frame, "delta", owner=owner))
        elif etype == "content_block_stop":
            index = _index_field(frame, owner="a 'content_block_stop' event")
            self._stopped.add(index)
            self._finalize(index)
        elif etype == "message_delta":
            owner = "a 'message_delta' event"
            delta = _object_field(frame, "delta", owner=owner, required=False)
            if delta.get("stop_reason") is not None:
                self._stop_reason = delta["stop_reason"]
                self.complete = True
            # The counts are cumulative and replace the earlier ones; a null count keeps the earlier
            # one, every key alike, as the SDK's accumulator does (W3.2-N1; anthropic 2.6.0
            # lib/streaming/_messages.py:547-556).
            usage = _object_field(frame, "usage", owner=owner, required=False)
            self._usage.update({key: value for key, value in usage.items() if value is not None})
        elif etype == "message_stop":
            self.complete = True
            self._message_stopped = True
        elif etype == "error" and self._error_frame is None:
            # Recorded, never raised (W3.1, fork Z1): `_drive_stream` turns it into the call's
            # verdict, and an offline reader of the bytes (the smoke reporters) folds on.
            self._error_frame = frame
        return None

    @property
    def error_frame(self) -> dict[str, Any] | None:
        """The first SSE `error` event the stream carried (its parsed `data`), or None."""
        return self._error_frame

    @property
    def stop_reason(self) -> str | None:
        """The stop reason the stream's `message_delta` carried, or None if none arrived."""
        return self._stop_reason

    @property
    def ended(self) -> bool:
        """`message_stop` arrived: the provider sent the whole body (W3.1, T3). A stream that did
        not end was cut on the way (a transport failure)."""
        return self._message_stopped

    @property
    def open_blocks(self) -> list[int]:
        """The started blocks that never got their `content_block_stop`, in index order."""
        return sorted(set(self._blocks) - self._stopped)

    @property
    def finished(self) -> bool:
        """The stream is a whole turn (W3.1, T3): every started content block got its
        `content_block_stop`, a `message_delta` carried a stop reason, and `message_stop` arrived
        (the event flow in https://platform.claude.com/docs/en/build-with-claude/streaming, read
        15 Nov 2026). `complete` is looser: a stop reason alone sets it."""
        return self.ended and not self.open_blocks and self._stop_reason is not None

    def _apply_delta(self, index: int, delta: dict[str, Any]) -> str | None:
        block = self._blocks.get(index)
        if (
            block is None
        ):  # a delta before its block start — defensive; never in a well-formed stream
            return None
        dtype = delta.get("type")
        if dtype == "thinking_delta":
            text = str(delta.get("thinking", ""))
            block["thinking"] = str(block.get("thinking", "")) + text
            return text  # the one event that feeds the live relay (Unit 3b)
        if dtype == "signature_delta":  # opaque; concatenated verbatim, never interpreted (inv 3)
            block["signature"] = str(block.get("signature", "")) + str(delta.get("signature", ""))
        elif dtype == "text_delta":
            block["text"] = str(block.get("text", "")) + str(delta.get("text", ""))
        elif dtype == "input_json_delta":
            self._json_buf[index] = self._json_buf.get(index, "") + str(
                delta.get("partial_json", "")
            )
        return None

    def _finalize(self, index: int) -> None:
        block = self._blocks.get(index)
        if block is not None and block.get("type") == TOOL_USE:
            buf = self._json_buf.get(index, "")
            # Parsed only now; the tool's own schema validates it at dispatch (`tool.validate`).
            # Parsing the tool input never raises here (W3.1, fork P1): input that does not parse
            # keeps the block's start `input` and is recorded in `failed_inputs`, which
            # `_drive_stream` refuses, so a reader of the captured bytes (hunt_smoke_thinking's
            # reporter) still gets to `write_fixtures`. ValueError, not only JSONDecodeError (its
            # subclass): `json.loads` raises a plain ValueError for an integer over 4300 digits.
            try:
                block["input"] = json.loads(buf) if buf else {}
            except ValueError:
                self._failed_inputs[index] = buf

    @property
    def failed_inputs(self) -> dict[int, str]:
        """The tool_use blocks whose input did not parse as JSON at their `content_block_stop`:
        index -> the accumulated `input_json_delta` text, as the model sent it."""
        return dict(self._failed_inputs)

    def assembled(self) -> dict[str, Any]:
        """The assembled response in `_ProviderResponse` shape. Blocks in content-index order; an
        unfinalized tool_use keeps its empty start `input` (execution waits)."""
        return {
            "type": "message",
            "role": "assistant",
            "model": self._model,
            "stop_reason": self._stop_reason,
            "content": [self._blocks[i] for i in sorted(self._blocks)],
            "usage": self._usage,
        }
