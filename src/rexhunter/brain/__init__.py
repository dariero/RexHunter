"""The brain socket — Pillar 5. Unit 1: the edge boundary. Unit 2a/2b: the provider adapter.

`parse_decision` is the ONE line (ADR §The What point 3) where a raw provider response becomes
a typed `Decision`. LLM output is untrusted input (invariant 3) — treated with the same
suspicion as scraped HTML — so raw bytes cross exactly one Pydantic boundary here and typed
objects only exist inward of it. A payload that does not validate raises `BrainParseError`
carrying the raw bytes (invariant 6); `run_hunt` records it as an `ErrorEvent` and ends the run
in a typed outcome, never a mystery string three functions deep.

Native tool calling, no text parsing (§The What point 2): the actionable signal is a structured
`tool_use` block (name, `input`, `id`). Reserved block names are the terminal decisions — the
model *calls* `hunt_complete` / `needs_help` rather than us parsing prose — so a structured
`catch` survives without ever reading free text. The `tool_use_id` rides onto `ToolCallDecision`
so the loop can stamp it on both the call and result events. Exactly one `tool_use` block is
actionable per turn: zero (nothing to do) or more than one (ambiguous — the loop runs one tool
per iteration) is a `BrainParseError`, not a silent first-wins.

Unit 2a adds the provider adapter (`adapter_brain_for`) over **httpx** — still no vendor SDK (the
loop stays SDK-free, ADR §The What point 1). The adapter POSTs through an INJECTED client, so this
module opens no connection of its own; a `MockTransport` gives the offline tests zero network.
Unit 2b splits out `build_request_body` + `request_headers` (shared with the paid smoke, one
request shape, no drift) and strips `title` from the derived tool schemas. Streaming and budget
accounting are later units.

W2.0 moves the transport onto the Anthropic SDK in RAW mode (ADR Pillar 5, the logged D1
exception): `anthropic_client` builds the one client (max_retries=0, the pinned wire), the SSE
assembler and `parse_decision` stay hand-rolled and still see the provider's own bytes, and SDK /
transport errors become the loop's provider-neutral `BrainCallError`; the loop imports no vendor
SDK. `request_headers` is gone: the factory owns the headers.
"""
