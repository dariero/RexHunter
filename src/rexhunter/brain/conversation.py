"""The shared request shape: the body (`build_request_body`), the tools array derived from typed
signatures (`build_tools`), and the `messages` array projected from the run's log
(`project_messages`), opened by the seed directive.
"""

import json
from collections.abc import Callable, Sequence
from typing import Any, cast

from rexhunter import decisions
from rexhunter.events import (
    ErrorEvent,
    ToolCallEvent,
    ToolResultEvent,
    TrajectoryEvent,
    WrapUpNoticeEvent,
)
from rexhunter.tools import ToolRegistry, default_view


def _strip_titles(schema: Any) -> Any:
    """Recursively drop `title` keys from a JSON schema. Pydantic's `model_json_schema()` emits a
    `title` at the object root and on every property; Anthropic's `input_schema` neither needs nor
    wants them, so we present the model a cleaner, provider-neutral schema. `additionalProperties`
    (emitted by the `@rex_tool` args-models' `extra="forbid"`) is KEPT — Anthropic accepts it."""
    if isinstance(schema, dict):
        items = cast("dict[str, Any]", schema).items()
        return {key: _strip_titles(value) for key, value in items if key != "title"}
    if isinstance(schema, list):
        return [_strip_titles(item) for item in cast("list[Any]", schema)]
    return schema


def build_request_body(
    *,
    model: str,
    max_tokens: int,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    system: str | None = None,
    thinking: dict[str, Any] | None = None,
    tool_choice: dict[str, Any] | None = None,
    cache_control: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The Anthropic Messages request body — shared by the adapter and the Unit 2b smoke so there
    is ONE request shape (no drift). Core keys are model / max_tokens / messages / tools; `system`,
    `thinking`, `tool_choice` and `cache_control` (`P5.1`) are OPTIONAL and only added when passed,
    so the Unit 2b smoke (passing none) keeps its captured shape and its guard
    (tests/test_smoke_offline.py) stays green.
    The always-omitted guards hold by construction on Sonnet 5.5: never
    `temperature`/`top_p`/`top_k` (→ 400 at any value under `anthropic-version: 2026-10-21`), never
    MANUAL thinking `{type:"enabled",budget_tokens}` (→ 400), and `messages` is passed through
    unchanged (no assistant prefill → 400). The thinking-off value is per model (`thinking_floor`):
    Sonnet 5.5 400s `{type:"disabled"}`, its lowest is `{type:"between_tools"}`."""
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages,
        "tools": tools,
    }
    if system is not None:
        body["system"] = system
    if thinking is not None:
        body["thinking"] = thinking
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if cache_control is not None:
        body["cache_control"] = cache_control
    return body


def build_tools(registry: ToolRegistry) -> list[dict[str, Any]]:
    """The Anthropic `tools` array: every registered tool plus the two reserved terminal tools.
    Each `input_schema` is DERIVED from a typed signature — the registry tool's args-model, or the
    terminal decision's Pydantic model — never hand-written (ADR §What point 1), then `title`-
    stripped (`_strip_titles`) for a clean provider-neutral schema. The terminal tools have no
    registry handler; the model calls them to signal completion (the D1 commitment)."""
    tools: list[dict[str, Any]] = [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": _without_defs_descriptions(_strip_titles(tool.json_schema)),
        }
        for tool in registry.registered()
    ]
    # A terminal model's class docstring is written for readers of decisions.py, and pydantic puts
    # it at the schema's top level, where the model would read it on every request. It is dropped
    # here: the tool-level description is the text meant for the model, and field descriptions stay.
    tools.extend(
        {
            "name": name,
            "description": description,
            "input_schema": {
                key: value
                for key, value in _without_defs_descriptions(
                    _strip_titles(model.model_json_schema())
                ).items()
                if key != "description"
            },
        }
        for name, model, description in decisions.TERMINAL_TOOLS
    )
    return tools


def _without_defs_descriptions(schema: dict[str, Any]) -> dict[str, Any]:
    # A nested model's class docstring lands in `$defs` as that entry's `description`, read by the
    # model on every request like the terminal classes' own; it is written for readers of the
    # code, so it is dropped the same way. Field descriptions inside an entry stay.
    if "$defs" not in schema:
        return schema
    definitions = cast("dict[str, dict[str, Any]]", schema["$defs"])
    return {
        **schema,
        "$defs": {
            name: {key: value for key, value in definition.items() if key != "description"}
            for name, definition in definitions.items()
        },
    }


def seed_directive(territory: str) -> str:
    """The opening user turn: name the territory and the tools it can call."""
    return (
        f"Hunt {territory} for AI-engineering job postings. Call sniff to investigate; "
        "call hunt_complete with your catch when done, or needs_help if you are stuck."
    )


def _render_result(event: ToolResultEvent, registry: ToolRegistry | None) -> str:
    # Rendered again from the stored bytes on every call, through the tool's own view; a tool not
    # in the registry, or no registry at all, gets the default rendering.
    view = (
        registry.get(event.tool).view
        if registry is not None and event.tool in registry
        else default_view
    )
    return view(event.raw_request, event.raw_response)


def project_messages(
    territory: str,
    context: Sequence[TrajectoryEvent],
    registry: ToolRegistry | None = None,
    *,
    seed: Callable[[str], str] = seed_directive,
) -> list[dict[str, Any]]:
    """Fold the trajectory log into a valid Anthropic `messages` array (P5 Unit 2c). This is a
    PROJECTION of the log (invariant 2), derived per brain call — not a second stored chat history.
    The seed directive opens it (`seed(territory)`: the sniff hunt's by default, the gym's for a
    board hunt); then each event maps to its conversational turn:

      - ToolCallEvent    -> the assistant turn. Since W2.3 (D7) the event stores the whole turn
        (`assistant_content`, the response's `content` array) and it is echoed EXACTLY as stored,
        every block in order: thinking and redacted_thinking blocks, text, the tool_use with its
        `caller` and the model's own `input`. An event written before W2.3 gets the old shape: its
        signed thinking block (if any), then a `tool_use` rebuilt from id/name/`raw_request`;
      - ToolResultEvent  -> a user turn with the matching `tool_result` (paired by `tool_use_id`),
        its content the tool's view of the stored bytes (`registry`); a tool that registers no
        view, or a call with no registry, gets the bytes decoded as UTF-8, any invalid byte
        shown escaped;
      - a FATAL tool ErrorEvent -> an `is_error` tool_result paired to the open tool_use (ErrorEvent
        carries no id, so we pair it with the last-opened call);
      - WrapUpNoticeEvent (`P5.1`) -> a text block after the tool_result in the user turn it
        follows (after the seed, when the run's first call is its last), placed where it was
        appended, so every later request carries the same bytes up to it.

    Skipped (not conversation): retryable ErrorEvents (a retry follows, superseded by its
    ToolResultEvent), `<brain>`/`<loop>`/`<capture>` failures (transport, loop and catch errors,
    not turns), and
    SniffEvent / PreyCapturedEvent / UsageEvent / ThinkingDelta (the stored turn, not its partial
    deltas, is what goes back).
    """
    messages: list[dict[str, Any]] = [{"role": "user", "content": seed(territory)}]
    open_tool_use_id = ""  # the id of the tool_use awaiting its result (for id-less ErrorEvents)
    for event in context:
        if isinstance(event, ToolCallEvent) and event.assistant_content:
            # The whole turn, echoed exactly as the API returned it (W2.3, D7, fork E1): nothing is
            # rebuilt, so the conversation stays append-only. A thinking block that is reordered,
            # edited or dropped is a 400, and on models with preserved thinking the prefix check
            # compares every earlier message, the tool_use included.
            turn: list[dict[str, Any]] = json.loads(event.assistant_content)
            messages.append({"role": "assistant", "content": turn})
            open_tool_use_id = event.tool_use_id
        elif isinstance(event, ToolCallEvent):
            content: list[dict[str, Any]] = []
            if event.thinking:
                # Lead with the model's VERBATIM signed thinking block (`P5` Unit 3c, invariant 6):
                # echo the exact bytes captured off the stream — NEVER rebuild. The signature is
                # bound to the block's content, so a re-serialised/normalised block would 400
                # ("thinking blocks cannot be modified") and abort the reconstructed turn.
                content.append(json.loads(event.thinking))
            content.append(
                {
                    "type": "tool_use",
                    "id": event.tool_use_id,
                    "name": event.tool,
                    "input": json.loads(event.raw_request),
                }
            )
            messages.append({"role": "assistant", "content": content})
            open_tool_use_id = event.tool_use_id
        elif isinstance(event, ToolResultEvent):
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": event.tool_use_id,
                            "content": _render_result(event, registry),
                        }
                    ],
                }
            )
            open_tool_use_id = ""
        elif isinstance(event, ErrorEvent):
            if event.retryable or event.tool in ("<brain>", "<loop>", "<capture>"):
                continue  # a retry follows / not a conversational turn
            # A fatal TOOL error — only reachable for a tool that already emitted a ToolCallEvent,
            # so open_tool_use_id is its id. (unknown-tool / bad-args errors abort the run before
            # any re-projection, so this branch never pairs against a stale/empty id.)
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": open_tool_use_id,
                            "content": event.error,
                            "is_error": True,
                        }
                    ],
                }
            )
            open_tool_use_id = ""
        elif isinstance(event, WrapUpNoticeEvent):
            block: dict[str, Any] = {"type": "text", "text": event.text}
            previous = messages[-1]
            if previous["role"] != "user":  # never reached: the loop appends it after a result
                messages.append({"role": "user", "content": [block]})
            elif isinstance(previous["content"], str):  # the seed alone: the first call is the last
                previous["content"] = [{"type": "text", "text": previous["content"]}, block]
            else:
                previous["content"].append(block)
    return messages
