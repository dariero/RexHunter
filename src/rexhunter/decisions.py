"""The brain's output and the loop's input: the decision types, a brain's call shape, and the
two terminal tools a model calls to end a hunt.

Every brain returns a Decision: the stub and the keyword baseline build one directly, and the
provider adapter validates a model's tool call into one (`boundary.parse_decision`). They live apart
from the loop and the adapter, so a brain names what it returns without importing the engine, and
each terminal tool's name, model and description sit in one place.
"""

from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from rexhunter import events

# Reserved tool names that map to terminal decisions rather than a registry dispatch. Unit 2a's
# adapter presents these to the model as tools (the D1 cross-unit commitment, honoured here).
HUNT_COMPLETE = "hunt_complete"
NEEDS_HELP = "needs_help"


class ToolCallDecision(BaseModel):
    """Run a tool with these args. In P5 the brain validates the provider's tool_use block
    into this; in P2.2 the stub brain constructs it directly (no model, no spend)."""

    tool: str
    args: dict[str, Any]
    tool_use_id: str = ""  # the provider's correlation key (P5); "" for the stub brain
    usage: events.UsageEvent | None = None  # per-call token cost (P5 Unit 2c); None = no spend
    assistant_content: bytes = b""  # the WHOLE turn: the response's `content` array as JSON bytes
    # (W2.3, D7), set by `boundary.parse_decision` on both paths; b"" for the stub/scripted brains
    # the attempt's raw I/O (W3.3); None = none. Kept out of the JSON schema: HuntComplete and
    # NeedsHelp derive the terminal tools' `input_schema` the model sees
    # (`conversation.build_tools`).
    exchange: SkipJsonSchema[events.BrainExchangeEvent | None] = None


class HuntComplete(BaseModel):
    """Terminal: the hunt is done. The outcome lives in runs (like P1) - no terminal event.

    `catch` names the postings the hunt judged worth a human verdict, each by reference (board,
    posting_id); on completion each reference this run's own posting-source results hold is
    written to the prey pen (status='awaiting_verdict') with the board's bytes, BEFORE the run
    closes (P4; `_capture_catch`). Capturing is an internal state write, not an externally visible
    side effect - Tiny Arms (invariant 4) is untouched: the human verdict, not Rex, is what later
    moves a captured row."""

    catch: list[events.PostingRef] = Field(
        default=[],
        description=(
            "A reference to each posting you read with read_posting in this hunt and judge worth "
            "a human's verdict."
        ),
    )
    # per-call token cost (P5 Unit 2c); None = no spend. Kept out of the JSON schema like
    # `exchange` (W3.4, W3.3-F1): the model is never shown a `usage` input.
    usage: SkipJsonSchema[events.UsageEvent | None] = None
    # the attempt's raw I/O (W3.3); None = none. Kept out of the JSON schema: HuntComplete and
    # NeedsHelp derive the terminal tools' `input_schema` the model sees
    # (`conversation.build_tools`).
    exchange: SkipJsonSchema[events.BrainExchangeEvent | None] = None


class NeedsHelp(BaseModel):
    """Terminal: Rex is stuck and wants a human. P2.2 ends the run cleanly with
    outcome="needs_help"; the durable-pause machinery (awaiting_verdict, park-and-persist)
    is P4. needs_help collapses to aborted trivially later; aborted can't be split back."""

    # per-call token cost (P5 Unit 2c); None = no spend. Kept out of the JSON schema like
    # `exchange` (W3.4, W3.3-F1): the model is never shown a `usage` input.
    usage: SkipJsonSchema[events.UsageEvent | None] = None
    # the attempt's raw I/O (W3.3); None = none. Kept out of the JSON schema: HuntComplete and
    # NeedsHelp derive the terminal tools' `input_schema` the model sees
    # (`conversation.build_tools`).
    exchange: SkipJsonSchema[events.BrainExchangeEvent | None] = None


type Decision = ToolCallDecision | HuntComplete | NeedsHelp
type Context = list[events.TrajectoryEvent]

# The live-reasoning relay sink (`P5` Unit 3b): the brain calls it with each streamed thinking
# delta; the loop's closure appends a ThinkingDelta write-ahead (inv 1) then the hub broadcasts it.
# Threaded to `brain()` at CALL time (the loop owns conn/run_id/publish), so the scheduler and
# `select_brain_for` are untouched. A non-streaming brain (stub/scripted) simply never calls it.
type ThinkingSink = Callable[[str], Awaitable[None]]
type Brain = Callable[[Context, ThinkingSink], Awaitable[Decision]]

# Concise, model-facing descriptions for the reserved terminal tools. These are prose (how the
# model should use the signal), NOT the schema — the schema is still DERIVED from the typed model
# (`model_json_schema()`), so ADR §What point 1 ("never hand-written schemas") holds.
TERMINAL_TOOLS: tuple[tuple[str, type[BaseModel], str], ...] = (
    (HUNT_COMPLETE, HuntComplete, "End the hunt. `catch` is the list of postings worth a verdict."),
    (NEEDS_HELP, NeedsHelp, "End the hunt and hand off to a human — Rex is stuck."),
)
