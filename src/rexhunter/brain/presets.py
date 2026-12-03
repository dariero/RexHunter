"""The fixed parts of a live hunt's request: the model, the default system prompt, the tool choice,
the thinking setting and its token budget, the prompt-cache field, and each model's lowest thinking
setting with `thinking_floor`, which reads it. The values are module constants, so the request
prefix stays byte-stable.
"""

from typing import Any

# The live model (D2, W2.5), named for the Unit 2b smoke call: every gated entrypoint and the
# daemon's `select_brain_for` run on it. Claude Sonnet 5.5: a request with no `thinking` field
# runs adaptive thinking (so the response carries `thinking` blocks), and sampling params, thinking
# budgets, assistant prefill, forced tool choice and `thinking: {type: "disabled"}` are all
# rejected with a 400. build_request_body sends no sampling params and adds no prefill, no caller
# passes a thinking budget, HUNT_TOOL_CHOICE is `auto`, and a thinking-off hunt sends
# `thinking_floor(SMOKE_MODEL)`. Each recorded run replays on the model it was recorded on
# (RECORDED_MODEL in each replay test).
SMOKE_MODEL = "claude-sonnet-5-5"

# The hunt directive as a stable system prompt (the thing the P2.2 stub brain never needed). It
# tells the model what sniff/hunt_complete/needs_help mean AND encodes Tiny Arms (invariant 4) in
# prose — Rex scouts and captures, a human decides. Kept module-level + frozen so the request prefix
# is byte-stable (prompt-cache friendly). Threaded via build_request_body(system=...).
HUNT_SYSTEM_PROMPT = (
    "You are Rex, an autonomous agent scouting AI-engineering job postings. Investigate a "
    "territory by calling the sniff tool. When you have gathered postings worth a human's verdict, "
    "call hunt_complete with them as your catch. If the territory is unworkable or you are stuck, "
    "call needs_help. You cannot apply, submit, message, or contact anyone — you only scout and "
    "capture; a human alone decides what happens to each catch."
)

# One tool per iteration. `disable_parallel_tool_use` caps the model to a single `tool_use`
# block, so a parallel-tool reply can't trip the 2a multi-`tool_use` reject and abort the hunt.
# `type:"auto"` still lets the model choose or terminate. Threaded via build_request_body; the
# 2b smoke omits it (unforced) and keeps its shape.
HUNT_TOOL_CHOICE: dict[str, Any] = {"type": "auto", "disable_parallel_tool_use": True}

# The thinking-on hunt shape (`P5` Unit 3, reused by the daemon live-wiring): adaptive thinking with
# summarized display, streamed as SSE. Defined ONCE here (the "one request shape" discipline) — the
# gated entrypoint (`hunt_smoke_thinking`) and the daemon `select_brain_for(live)` both read it, so
# the daemon streams reasoning through the SAME brain the harness proved, no drift.
HUNT_THINKING: dict[str, Any] = {"type": "adaptive", "display": "summarized"}
# Thinking tokens AND the tool_use share `max_tokens`, so a tight 1024 truncates into
# stop_reason=max_tokens (an incomplete tool_use the assembler can't finalize). 4096 clears both.
HUNT_MAX_TOKENS = 4096

# Prompt caching (`P5.1`): the top-level field turns on automatic caching, at the default 5-minute
# lifetime. No `ttl` is sent, because cost.py prices every cache write at the 5-minute rate. Only
# `select_brain_for`'s live branch and the wave's count pre-flight (`eval_wave`) send it.
PROMPT_CACHE: dict[str, str] = {"type": "ephemeral"}

# The lowest thinking setting per model (W2.2, F5, fork F1): what a thinking-off hunt sends, keyed
# by API model id like `cost.PRICE_PER_MTOK`, one row per model a hunt runs with thinking off.
# On Claude Sonnet 5.5, "`disabled` returns a 400 `invalid_request_error`"; its lowest setting is
# `between_tools` (up-front thinking off; progress updates between tool calls still come back as
# thinking blocks), and "`between_tools` takes no other field: `display`, `budget_tokens`, or
# `block_binding` sent with it returns a 400 error". A model with no row fails closed in
# `thinking_floor`, before any request is built: it has no off setting (Opus 5.5 and the Fable
# models reject both values), or its row is not added yet. Read 14 Nov 2026:
#   https://platform.claude.com/docs/en/build-with-claude/thinking ("Configuring thinking" table,
#   "Turning thinking off", #progress-updates)
#   https://platform.claude.com/docs/en/models/sonnet-5-5/migration-guide#thinking-on-by-default
#   https://platform.claude.com/docs/en/models/sonnet-5-5/migration-guide#turn-off-up-front-thinking
THINKING_FLOOR: dict[str, dict[str, str]] = {
    "claude-sonnet-5-5": {"type": "between_tools"},
}


def thinking_floor(model: str) -> dict[str, Any]:
    """The model's lowest thinking setting, as a fresh copy of its `THINKING_FLOOR` row (so no
    caller can edit the table). A model with no row raises ValueError: fail closed, never a guess
    that the API would answer with a 400."""
    row = THINKING_FLOOR.get(model)
    if row is None:
        raise ValueError(
            f"no lowest thinking setting for model {model!r} in brain.THINKING_FLOOR: add its row "
            "from the thinking docs before running it with thinking off"
        )
    return dict(row)
