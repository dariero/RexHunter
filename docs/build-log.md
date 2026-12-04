# RexHunter🦖 – Build log

One entry per slice and upgrade wave: the commits, the forks and who chose them, the tests, the
mutants and the wire baselines. The current position is in `AGENTS.md` § Build sequence; the
build order and the gates are in `rexhunter-adr.md` § Build sequence.

Everything below the rule moved verbatim from `AGENTS.md` § Build sequence at `c3054e0`, its lines
141–1152. Each line reads as it was written, so the opening "Current position" paragraph and the
per-slice list at the end describe earlier states. A new entry goes at the end of this file.

---

**Current position:** `P4` ✅ **done** · `P5` Unit 1 (edge boundary) ✅ **done** (`020283e`) ·
Unit 2a (provider adapter, offline) ✅ **done** (`edd4ec8`) · Unit 2b (the first paid call) ✅
**done** — one real Sonnet 5 call landed and parsed (`tool=sniff`), captured as a golden fixture
(`tests/fixtures/smoke_sonnet5.json`, invariant 6; it carries a live adaptive-thinking sibling
block, so it validates the 2a lenient scan on genuine output). `SMOKE_MODEL = "claude-sonnet-5"` (`"claude-sonnet-5-5"` since W2.5);
`build_tools` strips `title` from the derived schemas (Anthropic accepted them — confirmed by the
free `count_tokens` pre-flight); a shared `build_request_body` holds the Sonnet 5 guards (no
`temperature`/`top_p`/`top_k`, no `thinking`, no prefill; since W2.5 on Sonnet 5.5 too, as its docstring lists them); `smoke.py` is the paid entrypoint
(`--count-only` free pre-flight → one `messages` call → persist raw bytes → `parse_decision`),
hard one-call guard. **`P5` Unit 2c — brain-in-loop — ✅ done. ADR upgrade-map stage 3 CLOSED:** the
LLM drives a full hunt end to end (plan → tool runs → observation threads back into `messages` → next
iteration → typed outcome), replay-gated. *2c.1 (offline, no-spend) — ✅ done (`71ab898`):* the loop
projects the trajectory log into an Anthropic `messages` array (inv 2, `project_messages`), threads a
`HUNT_SYSTEM_PROMPT`, folds per-call usage into a running cost from `UsageEvent`s (inv 5,
`cost.fold_cost`) with a `COST_CEILING_USD` breaker, `classify` learns httpx transport/status failures
(429/5xx/timeouts → retryable; since W2.0 the adapter maps SDK/transport errors to a provider-neutral
`BrainCallError` that `classify` honours, and loop.py imports no httpx), and
`select_brain_for`/`REXHUNTER_BRAIN` gate the spender surface (stub default, opt-in `live`). The live
loop path sends `thinking: {type: "disabled"}` (`{type: "between_tools"}` since W2.5) + `tool_choice: {disable_parallel_tool_use: true}` –
bare one-`tool_use` replay turns until thinking
capture lands in Unit 3. *2c.2 (gated live) — ✅ done:* one budget-capped hunt (`rexhunter.hunt_smoke`,
`COST_CEILING_USD=0.05`, `MAX_ITERATIONS=3`) on `SMOKE_MODEL` against the mock-gym board — 2 brain
calls, `needs_help`, $0.0149. **Call two fired: the reconstructed assistant `tool_use` + user
`tool_result` (paired by `tool_use_id`) was accepted by the real API** — the never-run path is proven.
Each call's raw bytes captured as golden fixtures (`tests/fixtures/hunt_1ab26132…/call_0{1,2}.json`, inv 6);
`tests/test_hunt_replay.py` re-drives them offline to identical events (DoD #5). The daemon still drives
the **no-spend stub brain** (`stub.py`); daemon-lifespan live wiring is a later unit.
**▶ `P3` · Streaming hub — ✅ done. DoD #3 CLOSED.** The prototype poll is retired; the real in-process
broadcast hub now serves the live feed (pipeline: hunt task → SQLite append (write-ahead) → hub → SSE →
projection). *`P3.1` (hub + fan-out, offline) — ✅ done (`380e5af`):* `hub.py` — one bounded
`asyncio.Queue` per viewer; `publish()` offers a committed event to every queue via `put_nowait` and
DROPS a full queue (drop-and-resync), never awaiting (a slow viewer can't slow the hunter);
`Envelope(id, data)` carries the stored payload STRING so live-splice == catch-up bytes by construction;
a heartbeat is `id=None` → renders `": keep-alive\n\n"`, never advancing `Last-Event-ID`. Write-ahead
(inv 1) made structural: the publish choke SET is `{db.append_event, verdicts.capture_prey}` — the second
bypasses `append_event` for one-txn atomicity and the stub captures on every hunt, so BOTH publish,
strictly post-commit; `type PublishFn` threaded (default `None` → prototype/tests untouched) through loop +
scheduler; server lifespan feeds the hub + runs the heartbeat task. *`P3.2` (resume + gate) — ✅ done:*
`server.py` `snapshot_state` (open runs + prey pen + per-territory latest + `latest_id`, from the log,
inv 2), `catch_up` (`WHERE id > :last_seen`) and `stream_events` (register FIRST → catch-up → live-splice
with monotonic-id dedup; `finally` deregisters); `/events` repointed at the hub (`?since=` seed +
`Last-Event-ID` resume), `/snapshot` added, `/` does snapshot-then-stream. DoD #3 gate
(`tests/test_stage3_gate.py`): two viewers render byte-identical feeds; a viewer closed for a full hunt
reconnects via `Last-Event-ID` with zero gaps / zero dups (catch-up + splice + dedup, incl. the
≤-high-water drop); a full-queue viewer is dropped while the hunt completes unslowed. Verified
end-to-end through the real uvicorn server (curl `/events` streamed a full hunt's
`tool_call`/`tool_result`/`prey_captured` frames + heartbeats; `/snapshot` `latest_id` 0→3). Thinking stays
`{type:"disabled"}` (`{type:"between_tools"}` since W2.5) — P3 built its render target, does not consume it.
**▶ `P5` · Unit 3 — the `ThinkingDelta` relay — ✅ done.** Thinking is back on and Rex's reasoning
streams through the P3 hub. *`3a` (streaming transport, offline) — ✅ done (`a3e05b4`):* `brain.py`
`iter_sse_events` + `StreamAssembler` (90 lines, under the frugality threshold — no vendor SDK; invs
3/6 need the raw signed-block bytes the SDK's typed-delta layer hides; W2.0 kept them hand-rolled and
put only the transport on the SDK, raw mode – the D9 probe confirmed the typed layer re-serialises the
signed block, key order `signature,thinking,type`) fold a Sonnet 5 SSE response
into the SAME `_ProviderResponse` shape `parse_decision` consumes; display streams, execution waits
(tool_use `input` finalized only at `content_block_stop`). *`3b` (write-ahead relay, offline) — ✅ done
(`2c37708`):* `ThinkingDelta` joins the union (relay-only, skipped by `project_messages`); `Brain` gains
a call-time `ThinkingSink`, a loop-built closure over `(conn, run_id, publish)` that appends each delta
write-ahead (inv 1) then the hub broadcasts it — reusing `publish()`, no new fan-out. *`3c`
(signed-block replay + gate) — ✅ done, replay-gated (`c70f2f7`):* `ToolCallEvent.thinking` stores the
turn's VERBATIM signed block (inv 6); `project_messages` leads each reconstructed assistant turn with it,
echoed never rebuilt (the signature is bound to the exact bytes — a rebuild would 400). **One gated
thinking-on live hunt PROVEN** (`rexhunter.hunt_smoke_thinking`, `claude-sonnet-5`, adaptive+summarized,
`HUNT_MAX_TOKENS=4096`, `COST_CEILING_USD=0.20`, `MAX_ITERATIONS=3`): 2 brain calls, `completed`, $0.0187.
**Call two was accepted — the reconstructed assistant turn led with call one's verbatim signed thinking
block and the real API took it** (not a 400). Raw SSE streams captured as golden fixtures
(`tests/fixtures/hunt_32975e98.../call_0{1,2}.json`, inv 6); `tests/test_thinking_hunt_replay.py`
re-drives them offline to identical events (DoD #5). The daemon still drives the no-spend stub brain;
daemon-lifespan live wiring is a later unit.
**▶ `P5` · Daemon live-wiring — ✅ done.** The harness-proven streaming/thinking brain now runs in the
daemon: the lifespan streams Rex's reasoning to a real `/events` tab, bounded by a daemon-level (id-scoped)
spend budget. *`W.1` (brain selection + daemon budget, offline) — ✅ done:* the lifespan calls
`select_brain_for` honoring `REXHUNTER_BRAIN` (was hardcoded stub); `live` now selects the STREAMING/THINKING
adapter (`stream=True` + adaptive thinking, `HUNT_THINKING`/`HUNT_MAX_TOKENS` promoted to `brain.py`), not the
non-streaming one; `select_brain_for(default=)` routes `daemon_config`'s brain through stub mode (the
injectable lifespan seam) and the lifespan owns the paid client's close. The id-scoped ceiling
`DAEMON_SPEND_CEILING_USD` is the seq-scoped per-run ceiling's analogue: `daemon_spend_usd = cost.fold_cost`
over the whole log's `UsageEvent`s (`db.read_usage`, ALL runs along the global `id` cursor) — a fold over the
log, NOT a counter (inv 5: a counter drifts on a crash between the usage commit and the increment, and races
across concurrent hunts; the fold reconstructs spend exactly, one price table – an input to the fold, never
stored state; `prices=` defaults to `cost.PRICE_PER_MTOK` (W2.1) – two windows). `_bounded_hunt`
consults it BEFORE `run_hunt` and refuses to launch when over budget (Tiny Arms for money, inv 4 — the daemon
structurally cannot overspend; fail-closed whole-log window, rolling day-window deferred). `cost_ceiling_usd`
threaded scheduler→run_hunt; env knobs `DAEMON_SPEND_CEILING_USD`/`COST_CEILING_USD`/`MAX_ITERATIONS`. *`W.2`
(ThinkingSink under the real lifespan, offline) — ✅ done:* the loop-built sink closure (`conn`/`run_id`/hub
`publish`) proven write-ahead under `server.app.router.lifespan_context` — a delta-emitting brain injected via
`daemon_config`, viewer gated on a test `Event` to beat the delta race. Test-only (the plumbing was already
correct). *`W.3` (one gated live daemon hunt + browser smoke) — ✅ done, replay-gated:* one live hunt through
the real lifespan (`claude-sonnet-5`, thinking-on + streaming, `DAEMON_SPEND_CEILING_USD=0.005`, fresh
`REXHUNTER_DB`) — **$0.0224, ONE run, budget gate refused further hunts** (`daemon_spend_usd` == the run's
`fold_cost` == $0.0224 at the $3/$15 table the run was priced at; D6 reprices the same tokens to $0.014928).
The browser tab rendered Rex's reasoning streaming live: `thinking_delta` frames
committed DURING each brain call, interleaved with the verbatim-signed-block `tool_call`, `tool_result`,
`usage`, and an id-less `: keep-alive`. This hunt ended `needs_help` (the model judged the mock board
unworkable), so no `prey_captured` in THIS stream — that event's live streaming is covered by the free stub
smoke. Canonical `/events` stream captured as a fixture (`tests/fixtures/daemon_hunt_4688398b….sse`, inv 6);
`tests/test_daemon_stream_replay.py` re-drives it offline (monotonic ids, delta-before-tool_call, signed
block, paired tool_use_ids, usage folds to the spend, id-less heartbeat). Scope guard held: mock-gym only, no
ATS adapter, no frontend, no new tools. **Since `W.3`, the projection spine has shipped**
(`view`/`viewstate`/`render` – the pure `project(log)→ViewState` reducer, the ⊕ assembler, and the
retro-game renderer + verdict buttons + live verdict streaming; property-locked, commits
`0ceb1b3`→`0b40e20`) **and, on top of it, the game-state layer (`506ec2d`→`2d40d0d`, 2026-07-07,
all test-first + browser-verified):** the runs ⊕ overlay tier (run outcome/territory served from
the `runs` table — NO terminal event, the settled reconciliation stands; ghost cursor stamps the
CURRENT outcome, a pinned deferral); per-run budget ceilings recorded write-once at `start_run`
(4a — recorded input facts, not injected config; `db.connect` ALTERs the columns into pre-4a
files, so an upgrade never strands an existing log); the daemon ceiling + schedule INJECTED into
`finalize` the clock's way (4b — dormant territories representable via the
`last_started_at=None` pairing); the id-less `run_finished` pulse (`hub.notify` after the closing
commit — live closures only, structurally never shutdown-abort or boot-sweep); closed-run cards
pruned into per-territory tiles (fresh-kill / cracked-earth / hunting / dormant, cracked-earth
the documented proxy until park-and-persist); `turns` folded per ToolCallEvent; and depleting
HP/stamina bars + `data-rex` sprite hooks — **ADR Pillar 5 §6's "budget guards visible as
HP/stamina mechanics" is CLOSED.** *Then next: Step 7 — the aesthetic skin (pixel/CRT CSS, sprite
keyframes on `data-rex`, day/night scene, damage/feast cues, StaticFiles split — still no build
step); then `P5` extraction/strict mode + the live ATS (Greenhouse/Lever) adapter; then eval
tiers 2–3.*
**▶ W2.0 · Brain adapter on the Anthropic SDK – ✅ done (`2755e7f`→`7c4d883`, 2026-11-09).** The
adapter's transport moved from raw httpx to `anthropic` 2.6.0 in raw mode (D9a): `with_raw_response`
/ `with_streaming_response` hand the provider's own bytes to the hand-rolled `StreamAssembler` and
`parse_decision`, so every recorded fixture replays byte for byte (invariants 3 and 6 unchanged). No
model change: `claude-sonnet-5`, thinking defaults as before. `brain.anthropic_client` is the one
client factory (`max_retries=0` – the loop owns retries; wire pinned to `x-api-key` +
`anthropic-version: 2023-06-01` with an explicit `base_url`; no redirects; certifi trust store). SDK
and transport errors reach the loop as the provider-neutral `BrainCallError` (D1a); `loop.py`
imports no SDK and no httpx. Replay-gated offline, no paid call; 261 tests pass at `7c4d883`.
*Next: W2.1 (below). The API-version and Bearer-auth bump behind a free `count_tokens` check is
deferred to its own run.*
**▶ W2.1 · Prices and the custom-headers residual – ✅ done on branch `w2.1-prices-headers`
(`120457b`→`66e704d`, 2026-11-10), PR #1.** Offline: no paid call, no model change, no
wire bump. D6 prices `claude-sonnet-5` at the $2/$10 sticker ("is now the standard price"; was
$3/$15), and the table gains `claude-sonnet-5-5` ($2/$10), `claude-opus-5-5` ($4/$20) and
`claude-fable-5-1` ($10/$50), with a guard that the unknown-model fallback ($15/$75) is at least
the dearest row on each side. The table is an input to the fold (P1b, inv 5): `cost.cost_of` /
`fold_cost` take `prices=`, defaulting to `PRICE_PER_MTOK`; each replay test checks its live
report under the $3/$15 table its run was priced at, plus the exact fold under today's table.
Existing logs reprice: `daemon_spend_usd` over a pre-D6 log of `claude-sonnet-5` usage reads a
third lower.
`ANTHROPIC_CUSTOM_HEADERS` (H1a): `anthropic_client` gives every listed name the pinned value or
`omit`, so no value from the variable reaches the wire (residual in Stack → LLM). The review
found and closed R1, live at `cdc7c14`: a second spelling of a pinned name (the exact spelling
first, then a case variant) let the variable replace the key and the version, add
`Authorization`, and switch a beta on. 276 tests pass at `66e704d`. *Not in W2.1, each deferred to its own run:
the API-version and Bearer-auth bump (behind a free `count_tokens` check) and W2.2.*
**▶ W2.1b · Wire bump and F8 – ✅ done on branch `w2.1b-wire-bump` (`db94095`→`2a2a322`,
2026-11-14), PR #4.** One paid check, no model change (`SMOKE_MODEL` stays `claude-sonnet-5`).
F8: `smoke.py` no longer overwrites `tests/fixtures/smoke_sonnet5.json`. Each paid smoke writes a
new `smoke_<model>_<UTC time>Z.json`, reserved with `"xb"` before any call (an existing name
refuses at $0), dropped only while no paid reply has reached it, and written, flushed and closed
before parsing (inv 6); `fixture_dir` and `now` have no defaults. The wire (W1a): `anthropic_client`
pins `Authorization: Bearer <key>` and `anthropic-version: 2026-10-21`, with `x-api-key` and
`anthropic-beta` omitted – today's SDK 2.6.0 defaults, pinned so a later SDK default cannot move
them (a test fakes one); the SDK defaults alone (W1b) would fail open under H1a. Paid check
(Darie): `count_tokens` 200 over the new wire, then run `4c47b41b-5268-4da3-b787-9483b21d2c3f` on
`claude-sonnet-5`: 2 brain calls, `needs_help`, $0.0096. Its two responses are the new fixtures
(`tests/test_wire_bump_hunt_replay.py`, DoD #5); every earlier fixture replays unchanged. Also in
this run: `claude-fable-5-2` priced at $8/$40 (PR #3) and the branch + PR workflow (PR #2).
Keychain trust: not adopted – Darie, 13 Nov 2026 (the trust store stays certifi). 295 tests pass
at `2a2a322`. *Next: W2.2 (`between_tools`).*
**▶ W2.3 · The whole assistant turn, stored and echoed – ✅ done on branch `w2.3-verbatim-turn`
(`22c95b6`→`3c6269f`, 2026-11-14), PR #6.** One paid run, no model change (`SMOKE_MODEL` stays
`claude-sonnet-5`). D7 with forks V1, E1 and W1 (chosen 14 Nov under Darie's delegation): the new
`ToolCallEvent.assistant_content` holds the JSON bytes of the response's `content` array, every
block in order (V1). `parse_decision` fills it from the validated envelope on both the plain and the
streaming path; before, the plain path kept no block and the streaming path only its first
`thinking` block (F6). `project_messages` echoes it exactly as stored, the `tool_use` included with
its `caller` and the model's own `input` (E1: the docs say to send each assistant turn back exactly
as the API returned it, and on models with preserved thinking the prefix check compares every
earlier message). W1: new events fill only `assistant_content`; an event whose field is empty (every
event written before W2.3) keeps the old reconstruction – its `thinking` block, if any, then a
`tool_use` rebuilt from `id`, `name` and `raw_request`. `ToolCallDecision.thinking` and
`_extract_thinking_block` are gone. Free probe P (`count_tokens` on call two of the W2.1b hunt as
W2.3 builds it): P1 200 and P1b (P1 without `caller`) 200, both 1817 input tokens; the control P2
(an unknown key on the text block) 400, so `count_tokens` checks content blocks and the thinking-off
echo `[text, tool_use]` is accepted. Paid check (Darie): run `c1b41835-9206-4878-896f-fa13601a1f91`
on `claude-sonnet-5`, thinking on, streamed: 3 brain calls, `aborted` / `max iterations` (three
`sniff` calls, no `hunt_complete`), $0.0269. Call one is the first streamed response under
`2026-10-21`; call two, the first live request built from a stored whole turn (the signed thinking
block, then the `tool_use` with `caller`), was accepted; call three sent back two stored turns and
was accepted. Its three streams are the new fixtures (`tests/test_verbatim_turn_hunt_replay.py`,
DoD #5); every earlier fixture file is unchanged and still replays; in the three earlier hunt
replays, call two now carries the W2.3 echo, pinned offline. 325 tests pass at `3c6269f`. *Next: the
switch to Sonnet 5.5 (W2.2 + W2.5, plan B, Darie 14 Nov).*
**▶ W2.2 + W2.5 · The switch to Claude Sonnet 5.5 – ✅ done on branch `w2.2-thinking-floor`
(`c93e577`→`b6cd940`, 2026-11-14), PR #7, and branch `w2.5-sonnet-5-5` (`f8bc50a`→`8bed83c`,
2026-11-15), PR #8.** Plan B, forks chosen 14 Nov under Darie's delegation. W2.2 (F5, fork F1):
`brain.THINKING_FLOOR` holds the lowest thinking setting per model, `claude-sonnet-5`
`{type: "disabled"}` and `claude-sonnet-5-5` `{type: "between_tools"}` (the thinking docs and the
Sonnet 5.5 migration guide, read 14 Nov 2026: Sonnet 5.5 answers `disabled` with a 400, and
`between_tools` takes no other field). `thinking_floor(model)` returns a copy of the row; a model
with no row raises `ValueError` in `adapter_brain_for` and in the pre-flight body, before any
request (fail closed). Fork R1: each replay of a recorded run drives the adapter on the model it
was recorded on (`RECORDED_MODEL`) and asserts that model on the wire, and `disabled` on the
thinking-off runs. Part A left the Sonnet 5 wire unchanged (the pre-flight and adapter bodies are
byte-identical); 336 tests pass at `3ae8268`. W2.5 (D2): `SMOKE_MODEL = "claude-sonnet-5-5"`, so
every gated entrypoint and the daemon's `select_brain_for` (`REXHUNTER_BRAIN=live`) run on Sonnet
5.5; no live daemon run was made. Free probe K (`count_tokens` on Sonnet 5.5): K1, the thinking-off
body (`between_tools`), 200, 1743 input tokens; K2, the thinking-on body (adaptive,
`display: "summarized"`), 200, 1744; the controls 400, so `count_tokens` checks the thinking value:
K3 (`disabled`: "To turn thinking off on this model, send `"thinking": {"type": "between_tools"}`
instead of `{"type": "disabled"}`. The model does not think before responding. The short updates it
writes between tool calls come back as thinkin", cut there by the probe) and K4 (`between_tools`
with `display`: "Extra inputs are not permitted"). Paid checks (Darie, $0.028018 of a $0.25 cap):
run `5b62bc48-7577-4a52-b003-bdabf592061d`, thinking off, plain: 3 brain calls, `needs_help`,
$0.013476. Each turn came back `[text, tool_use]` with 0 thinking tokens and no progress-update
block; calls two and three sent back one and two stored thinking-off turns and were accepted (the
first live `messages` send-back of a stored thinking-off turn; the prefix check passed). Run
`54590aec-de50-4727-a0a2-9e533fb02efa`, thinking on, streamed: 3 brain calls, `needs_help`,
$0.014542. Call one did not think (`[tool_use]` only); calls two and three each carried one
summarized, signed thinking block; the SSE event and delta types are those of the Sonnet 5
recordings; call three sent back call two's signed block and was accepted (the first live send-back
of a Sonnet 5.5 thinking block). Their responses and streams are the new fixtures
(`tests/test_sonnet_5_5_hunt_replay.py`, `tests/test_sonnet_5_5_thinking_hunt_replay.py`, DoD #5);
every earlier fixture file is unchanged and still replays, each recorded hunt on `claude-sonnet-5`
(R1). Still offline only or unverified: a turn with two thinking blocks; whether a thinking block
is up-front reasoning or a progress update; the "interrupted before it finished" truncation shape;
the tool descriptions, as the replays register their own `sniff` while the live runs sent
`stub.sniff`'s docstring (call three of the thinking-on run quotes it); and a `display` dropped
from `HUNT_THINKING`, caught only by the wire literals of two replay tests. Earlier lines of this
section that name `claude-sonnet-5` as `SMOKE_MODEL` or `disabled` as the live thinking-off value
describe the state before this entry. 350 tests pass at `8bed83c`. *Next: W3. New for it:
`tests/test_hunt_smoke_thinking_offline.py` leaves two `rexhunter-think-*` temp directories per
suite run, and `tests/test_stage5_gate.py` intermittently raises an aiosqlite
`PytestUnhandledThreadExceptionWarning`.*
**▶ W3.1 · The cut-stream guard – ✅ done on branch `w3.1-cut-stream-guard` (`6717f4b`→`2df2e20`,
2026-11-15), PR #9.** Offline: no API call of any kind, no model change, no wire change (the four
wire-check bodies, a plain turn, a streamed turn, the pre-flight and an echoed second turn, are
byte-identical to `e1a22b4`'s; cp1 §8, cp5 §3.4). Labels are W3.1's (cp files: this run's
checkpoint reports). Forks chosen 15 Nov by rex-orchestrator under Darie's delegation: W3.1-S1,
W3.1-T3, W3.1-P1, W3.1-Z1 with Z-stop, W3.1-A1; W3.1-U1 by Darie herself. The hazards at `e1a22b4`
(cp1 §4): W3.1-H1, a cut `hunt_complete` (its start `input` `{}`) closed the run `completed` with
an empty catch; W3.1-H2, a cut `sniff` aborted as "invalid tool args" with no response bytes;
W3.1-H3, a closed `tool_use` whose input was not JSON raised `JSONDecodeError` in `_finalize`,
reaching the `<loop>` catch-all with no bytes, and hunt_smoke_thinking's reporter raised before
`write_fixtures`; W3.1-H4, an SSE `error` frame was ignored and the closed `tool_use` dispatched;
W3.1-H5, `stop_reason` was never read on the decision path (`parse_decision` acted on a `tool_use`
whatever the stop reason). Now a turn that did not finish never reaches `_run_tool` or a terminal
decision (`tests/test_cut_stream_guard.py`, 46 tests). `_drive_stream` checks, after the read:
W3.1-Z, the first `error` frame ends the read (Z-stop) and fails the call with the status its type
stands for (`brain.STREAM_ERROR_STATUS`, the 11 rows of the errors page, read 15 Nov 2026; a type
with no row is fatal, status None), retryable iff 429 or 5xx (`_retryable_status`, shared with
`brain_call_error`), its `raw_response` the frame's own `data` bytes; W3.1-T, a body that ends on a
frame boundary before `message_stop` is a retryable `BrainCallError` with the assembled bytes,
retried within `retry_budget` ("brain call failed"); W3.1-T3, a body that reached `message_stop`
with a block left open or no stop reason is a `BrainParseError`; W3.1-P, a closed `tool_use` input
that does not parse (`ValueError`, so an integer over 4300 digits too) keeps the block's start
input and is a `BrainParseError`, and the fold never raises on it, so the reporter reaches
`write_fixtures`. Then `parse_decision` (W3.1-S): any `stop_reason` but `tool_use`, `None`
included, is a `BrainParseError`, checked before the usage is read. Each `BrainParseError` ends the
run `aborted`, "malformed provider response" (W3.1-A1), with one `<brain>` ErrorEvent carrying the
bytes and the cause in `detail` (`stop_reason='max_tokens'`, the open blocks, the unparsed text).
Each check has its mutant, red then reverted (W3.1-M1 to W3.1-M22, cp2 to cp5b). The docs (stop
reasons, streaming, thinking, errors and the tool-use pages, read 15 Nov 2026, saved with sha256 in
cp1 §2): no page tells a client to run a tool when `stop_reason` is not `tool_use` (the thinking
page, read 19 Nov 2026, continues a turn that stopped on `max_tokens` soon after a tool call with
"a `tool_result` for each `tool_use` block in that turn": fork S2, not taken; W3.4b), and none states
where an error frame can arrive, what follows it, or whether a cut `tool_use` gets its
`content_block_stop`. No cut shape has been seen live: there was no paid run, and every cut and
error stream is built in the tests. The Unit 3a line above ("display streams, execution waits")
holds for every cut shape only from W3.1 on. 396 tests pass at `2df2e20`. Open (cp1 §6-7, cp2 §2,
cp5 §3.5, cp6): **W3.1-U** (Darie, W3.1-U1, 15 Nov): a call the guard refuses appends no
UsageEvent, so `cost.fold_cost`, the per-run ceiling and `daemon_spend_usd` do not count it;
measured with `retry_budget=2` and `max_iterations=3`, a plain or streamed `max_tokens` turn and a
stream cut before `message_delta` each gave 3 UsageEvents at `e1a22b4` (one per dispatched
iteration) and give 0 now, an error frame that ends the body after the `tool_use` gave 3 and gives
0 from W3.1-S1 on, and one inside an otherwise finished stream gave 3 and gives 0 from W3.1-Z1 on;
a 5xx or a reset mid-stream appended none before W3.1 either. **W3.1-O1 to W3.1-O5**, provider
bytes that still reach `<loop>` without them: a `data:` line that is not JSON (a body cut inside a
`data:` line too), a frame that is not an object, a frame missing `index`, `content_block` or
`delta`, a value of the wrong type in those or in `message` or `usage` (a non-integer `index`, a
non-object `content_block`, `delta`, `message` or `usage`), and a token count that is not a number
on a `tool_use` turn (`int()` in `_extract_usage`); W3.1-O1 to W3.1-O4 also make the reporter raise
before `write_fixtures`. **W3.1-K1**: Z-stop cannot act behind hunt_smoke's `CapturingTransport`,
which reads the whole body first (`CapturingTransport.handle_async_request`). The new retries run
with no backoff, like every brain retry (`loop._call_brain`). *Next: W3 run 2 (retries and backoff;
W3.1-U and W3.1-K1 sit next to it). `tests/test_hunt_smoke_thinking_offline.py` still leaves two
`rexhunter-think-*` temp directories per suite run (the two new harness tests leave none), and
`tests/test_stage5_gate.py` still intermittently raises the aiosqlite
`PytestUnhandledThreadExceptionWarning`.*
**▶ W3.2 · Retries that wait, both ceilings before every brain attempt, refused calls counted – ✅
done on branch `w3.2-retries-and-ceilings` (`4d72e82`→`8569e62`, 2026-11-15/16), PR #10.** Offline:
no API call of any kind, no model change, no wire change (the four wire-check bodies are
byte-identical to `8fdd92a`'s, and a retried body equals the first). Labels are W3.2's (cp files:
this run's checkpoint reports). Forks chosen 15 Nov by rex-orchestrator under Darie's delegation:
W3.2-U2a with X1-move, W3.2-C1, W3.2-B2 as written (Jfull + Cap8), W3.2-Y1; U2 and the R2-RV1 fix
are Darie's own rulings. "Fragility #2" and "#4" are items of the W3 plan (D8, Darie 9 Nov: fix all
four in W3): #2, a retry runs again at once; #4, the spend ceilings are checked too rarely (#1, the
context window, and #3, raw SSE bytes, are W3 run 3). The hazards at `8fdd92a`: W3.2-H1 (#2),
`_call_brain` re-sent a retryable BrainCallError at once; W3.2-H2 (#2), `_run_tool` re-ran a
TimeoutError or RetryableToolError at once; W3.2-H3 (#4), the daemon ceiling was checked once per
hunt, before `run_hunt`; W3.2-H4 (= W3.1-U), a 200 the boundary refused appended no UsageEvent;
W3.2-H5 (#4), the per-run ceiling was checked once per iteration, so a retried call made
`retry_budget + 1` requests with no check between them. **U2** (Darie, 15 Nov, replacing her W3.1-U1
ruling: "a refused call's usage gets a UsageEvent before its ErrorEvent") closes the W3.1 entry's
open W3.1-U. As built (W3.2-U2a, `4d72e82`): `BrainParseError` and `BrainCallError` carry `usage`;
`brain._refused_usage` reads a refused 200's count and never raises, and a count that does not read,
or that the fold cannot price (the W3.2-RV1 pricing check: `cost.cost_of` once, so an unpriceable
count cannot make every later fold raise), is not counted and its ErrorEvent says "usage not
counted"; `_call_brain` and `run_hunt`'s BrainParseError clause append it before the ErrorEvent
(write-ahead). X1-move: the accepted turn's `_extract_usage` now runs after the three later
refusals, so a refused turn with an unreadable count ends "malformed provider response" with its
bytes, not `<loop>`. The U2a table (cp1 §7; `retry_budget=2`, 100 input and 20 output tokens per
literal response): a plain or streamed `max_tokens` turn, W3.1-T3, W3.1-P, two or no `tool_use`
blocks, a `tool_use` without `id` and a bad `hunt_complete` catch went 0 → 1 UsageEvent ($0 →
$0.0004 each); a stream cut before `message_stop` ($0.0012) and a retryable error frame ($0.00063)
0 → 3, one per attempt; a fatal error frame 0 → 1; still not counted: a reset mid-stream
(W3.2-U2b), an error frame before `message_start`, a status error, an envelope-invalid body and a
count that does not read; every other outcome is unchanged. **C1** (`3f421ff`): `_call_brain`
re-reads the log and checks both ceilings before every attempt, a retry included: the run's fold
against `cost_ceiling_usd`, then, when set, `cost.fold_cost(db.read_usage(conn))` against
`daemon_spend_ceiling_usd`, which `run_hunt(daemon_spend_ceiling_usd=None)` gets from
`_bounded_hunt` (injected, never recorded on the runs row, 4b). New abort reason "daemon spend
ceiling" ("cost ceiling" when both trip: it is checked first). The bound: a run, or the daemon, goes
past its ceiling by at most the one call each hunt has in flight, of the calls the log counts
(W3.2-X16). Measured: a $0.01 daemon ceiling stops a hunt at 2 calls, $0.016 (3 calls, $0.024, at
`8fdd92a`); two concurrent hunts stay within the ceiling plus one call each (≤ $0.026; $0.048 at
`8fdd92a`). **B2 + Y1** (`a1ff3f5`): `loop.backoff_delay(retry, retry_after=None)` is full jitter, a
uniform draw in [0, min(8, 0.5 × 2^(retry-1))] s, then at least `min(retry_after, 8)` (60 s since W3.4);
`BACKOFF_BASE_S = 0.5` and `BACKOFF_CAP_S = 8.0` are anthropic 2.6.0's `INITIAL_RETRY_DELAY` and
`MAX_RETRY_DELAY` (`_constants.py:14-15`). `brain._retry_after` reads a status response's
`retry-after` in seconds only (finite, ≥ 0; an HTTP-date, `retry-after-ms` and anything else are
ignored). `_call_brain` and `_run_tool` await `loop.retry_wait` (default `asyncio.sleep`) after the
attempt's events commit, only before a retry; the next attempt re-checks both ceilings. Y1:
tests/conftest.py's autouse `retry_waits` records every wait and never sleeps. With the default
`retry_budget=2` a failing brain call now waits at most 0.5 s + 1 s, 3 s + 3 s with `retry-after:
3`, and at most 8 s + 8 s (60 s + 60 s since W3.4). Risk notes: a full-jitter wait can be near 0 s, so a retry can still
follow almost at once; a `retry-after` above 8 s is cut to 8 s (60 s since W3.4; W3.2-X6; the rate-limits docs say to
wait that many seconds), so such a retry likely fails within the budget, and making it fatal
instead is Darie's call (ADR:126). Parked, not taken: Jsdk (the SDK's own jitter) and Cap60 (Cap60 taken in W3.4).
**R2-RV1** (`8569e62`): found by review 2 (on C1), pre-existing at `8fdd92a`, widened by C1 (an
in-run `read_usage` before every attempt), fixed in W3.2 on Darie's ruling of 15 Nov (W3.2-F2a +
W3.2-F3). A daemon-shutdown cancel that landed inside an in-run SELECT (`async with
conn.execute(…)`'s `__aenter__`) while another connection committed left the stepped statement in
aiosqlite's worker, so the shielded `finish_run` failed at once with `database is locked`
(SQLITE_BUSY_SNAPSHOT): the run stayed `outcome IS NULL`, the cancel was lost, and `_bounded_hunt`
swallowed the error, so the territory loop relaunched hunts. Now `db.read_events` and
`db.read_usage` use `execute_fetchall` (one worker call, no statement left open); `run_hunt`'s
cancel clause always re-raises the cancel and logs a failed write, and the boot sweep then closes
that run 'crashed' (DoD #1); and `_bounded_hunt` re-raises a CancelledError for any exception
raised while it is being cancelled. The red tests hold the read with a progress handler (gates, not
timing); the F1 and F3 branches have their own tests. **Process:** reviews 1 to 3 ran as
three-reviewer workflows with a refuter per finding; from 15 Nov 23:30 AEDT, Darie's ruling: no
subagents, workflows or adversarial checks to the end of W3.2 (the rest self-reviewed in
session). 466 tests pass at `8569e62` (396 at `8fdd92a`): the new
tests/test_retries_and_ceilings.py and the fixture in tests/conftest.py; no existing assert
changed. No live run was made. Open: W3.2-U2b (a reset
mid-stream: billed, uncounted); W3.1-X9, W3.1-K1, W3.1-O1 to W3.1-O5 (the accepted-turn W3.1-O5
included); W3.2-X17 (hunt_smoke's `CapturingTransport` drops `retry-after`); Jsdk and Cap60
(parked); W3.2-N1 (a null `input_tokens` in `message_delta`); the count types: a negative count
lowers the fold (W3.2-RV12), a bool, numeric-string or float count is read as a number, and a
priceable huge count (313-314 digits) prices to inf and latches both ceilings (typed); W3.2-RV1b (an
accepted turn's unpriceable count, 315-4300 digits, is written and every later fold raises; since C1
a hunt under a daemon ceiling then ends `<loop>` at its next attempt); W3.2-X16 (the bound covers
only the calls the log counts); W3.2-R2-RV14 (budget aborts append no event: an ADR:126 note,
Darie's); W3.2-R2-M (the launch gate's `>=` unpinned); the `capture_prey` atomicity edge (a cancel
between its two INSERTs; INFERRED, not probed); and the intermittent aiosqlite
`PytestUnhandledThreadExceptionWarning` (tests/test_stage5_gate.py, as before W3.2). *Next: W3 run 3
(fragility #1 and #3). `tests/test_hunt_smoke_thinking_offline.py` still leaves two
`rexhunter-think-*` temp directories per suite run.*
**▶ W3.3 · The brain reads what it uses, and every attempt stores its bytes – ✅ done on branch
`w3.3-context-and-raw-bytes` (`c3b7372`→`1df8bdc`, 2026-11-17), PR #11.** Offline: no API call of
any kind, no model change, no wire change (the five wire-check bodies, a plain turn, a streamed
turn, the pre-flight, the second request of a two-turn hunt and a retried attempt, are
byte-identical to `070ed9a`'s). Labels are W3.3's (cp files: this run's checkpoint reports). Darie's
decisions of 17 Nov 2026, in her words: "Весь разговор, узкое чтение" (the model keeps the whole
conversation; the read from the log is narrowed) and "Новое событие на попытку" (one new event per
brain attempt, with its request and response bytes). Forks chosen 17 Nov by rex-orchestrator under
her delegation: W3.3-W, W3.3-E2, W3.3-R1, W3.3-S1, W3.3-X2. "Fragility #1" and "#3" are items of the
W3 plan (D8, Darie 9 Nov): #1, the brain's context read; #3, the raw SSE bytes, with the
request-bytes gap. The hazards at `070ed9a`: W3.3-H1 (#1), `_call_brain` read the whole run before
every attempt (`db.read_events`) and decoded every row, ThinkingDeltas included, though a call uses
four types, so a stored row of another type that did not validate ended the run at `<loop>`; W3.3-H2
(#3), a call's response bytes were not stored as received (the plain path kept only the parsed turn,
the stream path read text lines and kept a re-encoded assembly); W3.3-H3, the request body sent was
stored nowhere; W3.3-H4, a terminal decision appends no event (ADR:128, :220), so the last call's
bytes left no trace and a dead run could not become a fixture from its log alone (ADR:30). **W**
(`c3b7372`): `db.read_context` reads the run's `db.CONTEXT_TYPES` (`tool_call`, `tool_result`,
`error`, `usage`: the types `brain.project_messages` turns into `messages` and the per-run spend
fold reads), a type filter in SQL, one `execute_fetchall` (the R2-RV1 property); on both recorded
Sonnet 5.5 runs it projects the same messages as the whole read at every point of the run. **E2, R1,
S1, X2** (`1df8bdc`): the new `BrainExchangeEvent` (`raw_request: bytes`, `raw_response: bytes |
None`, `status: int | None`) rides on the Decision (an `exchange` field), on BrainParseError and on
BrainCallError, and the loop appends it before the attempt's UsageEvent, ErrorEvent or ToolCallEvent
(its ThinkingDeltas, written during the call, come first). `raw_request` is the body httpx2 put on
the wire (`http_request.content`, or the SDK error's `request`); `raw_response` is the body as
received, content-decoded: `read()` on the plain path, every chunk `iter_bytes` gave on the stream
path, framed into lines by `_received_lines` (httpx2's own `aiter_lines` over a tee, equal to
`iter_lines` at every chunk size tested), so a reset mid-stream keeps the bytes before the cut;
`status` lets a 429 or 529 attempt replay as one; both are None when no response arrived (a
connection failure). The event is committed and never published; `server.catch_up` and
`viewstate._LOG_ROWS_SELECT` leave it out and `view._apply` folds it to nothing. A brain that
reports no bytes (the stub and scripted brains) writes none. Every existing event keeps its bytes
(`raw_request=b""` on the `<brain>` and `<loop>` ErrorEvents; `BrainParseError.raw` and
`BrainCallError.raw_response` the assembled bytes on the stream path). Before commit, the wire check
found the carrier field in the terminal tools' `input_schema` (HuntComplete and NeedsHelp derive it;
every body about doubled): `SkipJsonSchema` keeps it out, pinned by
`test_the_exchange_never_reaches_the_tools_the_model_sees`. Bytes measured on the two recorded
Sonnet 5.5 runs, per call: requests 3689 to 4548 B (thinking off) and 3721 to 5851 B (on), responses
738 to 823 B and 2361 to 6474 B, stored payloads 5977 to 15549 B; a 50-call run is INFERRED at about
1.0 MB (off) to 3.5 MB (on) stored, quadratic in the calls. A run rebuilds from its own log: its
exchanges, served back in order, give the same requests byte for byte and identical events (DoD #5,
ADR:30; both recorded runs and a 529-then-needs_help run). Reds: the 8 hazard tests (W3.3-H1 ×2 at
`070ed9a`, W3.3-H2 to W3.3-H4 ×6 at `c3b7372`) and 31 existing exact event sequences (29 in
tests/test_retries_and_ceilings.py through `_hunt`, one in each Sonnet 5.5 replay), green by the
pinned edits; 0 `assert` lines changed or removed. The five pinned edits (W3.3-P1 to W3.3-P5): the
R2-RV1 hold's parametrize id `read_events` → `read_context`
(tests/test_retries_and_ceilings.py:1250, wording at :1208 and :1272); a filter that drops only
`BrainExchangeEvent` in `_hunt` (:257) and in each Sonnet 5.5 replay's `_replay`
(tests/test_sonnet_5_5_hunt_replay.py:117, tests/test_sonnet_5_5_thinking_hunt_replay.py:163); the
tests/test_hunt_smoke_thinking_offline.py:8 docstring. Mutants W3.3-M1 to W3.3-M13 (M6 measured as
W3.3-M6a and W3.3-M6b), each red on a scratch copy of its commit's tree. Docs (read 17 Nov 2026,
quotes in cp1 §2): the docs allow cutting older turns ("If your own code writes the summary, or cuts
older turns without one, remove the kept turns' thinking or send `"drop_block"`",
preserved-thinking/change-tools-or-instructions), at the cost of the kept turns' thinking on a model
with preserved thinking, Claude Sonnet 5.5 among them; a `tool_result` must immediately follow its
`tool_use`, and a tool-use turn's thinking blocks go back complete and unmodified. The ADR's revisit
trigger, 100,000 input tokens: about a tenth of Sonnet 5.5's 1M window, and 9 to 15 times the
projected input of a run's 50th call (about 6.8K tokens thinking off, 10.6K on, at the measured
growth per turn). No live run was made. 516 tests pass at `1df8bdc` (466 at `070ed9a`): the new
tests/test_context_read.py (5) and tests/test_brain_exchange.py (45). Open: W3.2-U2b (a reset
mid-stream is billed and uncounted; its partial bytes are now stored); W3.1-X9; W3.1-K1; W3.1-O1 to
W3.1-O5; the W3.2 count items (W3.2-N1, W3.2-RV12 and the count types, W3.2-RV1b, W3.2-X16) and the
rest of the W3.2 entry's open list; the attempts that end at `<loop>` (W3.1-O1 to W3.1-O5, a
non-network `APIConnectionError` cause, a failing sink write) store no exchange (W3.3-E2 as chosen;
the O-items' typed fix brings them in); a transport failure replays from the log only approximately
(its ErrorEvent names the exception); SSE line endings are UNVERIFIED (no page states them; every
recorded stream is LF only); W3.3-F1 (Darie's: at `070ed9a` the model already sees an optional
`usage` input on `hunt_complete` and `needs_help`; it is overwritten after validation, but a
malformed one refuses the turn, and the fix changes the wire) and W3.3-F2 (Darie's: the decisions
have no model_config, so before W3.3 an unknown `exchange` key in `hunt_complete`'s input was
ignored; now a malformed one refuses the turn and a well-formed one is overwritten); the wire
check's body 4 baseline is `f551d65e…0c05` (W3.2-X11: the ON FILE `25d12acc…3abe` is not
reproducible). *Next: W4. `tests/test_hunt_smoke_thinking_offline.py` still leaves two
`rexhunter-think-*` temp directories per suite run, and `tests/test_stage5_gate.py` still
intermittently raises the aiosqlite `PytestUnhandledThreadExceptionWarning`.*
**▶ W3.4a · Strict token counts, typed malformed frames, a counted reset, retry-after up to 60 s,
no usage in the terminal tools – ✅ done on branch `w3.4-spend-and-boundary` (`a19010f`→`7d18078`,
2026-11-17), PR #12.** Offline: no API call of any kind, no model change; one approved wire change
(F1). Labels are W3.4's (cp files: this run's checkpoint reports). Darie's decisions of 17 Nov
2026, in her words (each the planner's recommended option): "U2b: считать обрыв", "Строгие
счётчики", "Ждать до 60 с", "F1: убрать usage из схемы", "RV14: заметка в ADR" and "Оркестратор +
merge, живая охота". Forks chosen 17 Nov by rex-orchestrator under her delegation: counts-1 (one
reader; the bound `brain.MAX_TOKEN_COUNT = 10_000_000`; the pricing check dropped), frames-1 with
1a, reset-1 with 1a; N1 and `loop.RETRY_AFTER_CAP_S = 60.0` as planned. **Counts** (`a19010f`;
W3.2-RV12, the count types, W3.2-RV1b, W3.1-O5): `brain._read_usage`, the one reader for the
accepted and the refused path, reads `input_tokens` and `output_tokens` only, each a Python int that
is not a bool, 0 to 10,000,000 (a validation limit, ten times Claude Sonnet 5.5's 1M window; a call
then prices at most $900); an absent count reads 0, as before. A refused turn whose count fails is
not counted and its ErrorEvent says so; an accepted one is refused "malformed provider response"
with its bytes and exchange, and writes no UsageEvent. Reds at `9106c23`: a refused -5,000,000
count folded to -$9.9998; a bool, a numeric string, a float, a negative count and one past the
bound were counted, or dispatched on an accepted turn; a 401-digit accepted count was written and
the next fold raised (`<loop>`); a word, null or a list on an accepted turn reached `<loop>`. An int
over 4300 digits fails pydantic's envelope ("number out of range"), typed (4 guards). **N1**
(`e3f4fee`, W3.2-N1): a null count in `message_delta` keeps the earlier count, every key, as
anthropic 2.6.0's accumulator does (lib/streaming/_messages.py:547-556); red: message_start's 100
was overwritten. **Frames** (`193e901`, W3.1-O1 to O4): `_drive_stream`'s guard catches ValueError
(the int-limit one included) and `StreamAssembler.feed`'s new MalformedFrame (not an event type),
never the sink. A frame that does not parse, unterminated and last on a body that ended before
`message_stop`, is the cut (retried, W3.1-T); every other malformed frame is a BrainParseError with
the bytes and the counts so far and its exchange. Under 1a an `index` is an int and a
`content_block`, `delta`, `message` or `usage` an object; an absent optional field, an unknown event
type or field and a delta or stop for an index never started are read as before. Reds: 28 cases
ended at `<loop>` without bytes, and 4 values `int()` or `dict()` coerced were accepted. **Reset**
(`d3a72a2`, W3.2-U2b): a transport failure during the line read is the retryable BrainCallError,
its text unchanged (plus the note when the counts do not read), with the counts the frames
reported, so each attempt appends its UsageEvent before its ErrorEvent; `raw_response` stays None, a
frame whose closing blank line never came is dropped, and a reset after `message_stop` is counted,
then retried. The adapter's outer clause stays, for a failure outside the line read. Red: `[E, ERR]`
three times where `[E, U, ERR]`. **Cap60** (`2ccb2ad`): a brain retry waits at least
min(`retry-after`, 60 s); the jitter (0.5 s base, 8 s cap) and the tool retries are unchanged; red:
`retry-after` 30, 60 and 90 waited 8 s. **F1** (`7d18078`, W3.3-F1): `usage` leaves the
`hunt_complete` and `needs_help` schemas through `SkipJsonSchema`, like `exchange`; a model-sent
`usage` is still validated (W3.3-F2). **RV14** (W3.2-R2-RV14): a reconciliation note after ADR:130,
a budget abort closes its run through `runs.outcome` and appends no event, and a refused launch
starts no run. Wire (five bodies, a MockTransport capture): commits 1 to 5 byte-identical to
`9106c23` (1 `ac3af52e…7b66` 3739 B, 2 `21290c02…9c30` 3771, 3 `03abc056…08a4` 3721, 4
`f551d65e…0c05` 4150, 5 = 2); from F1 on, 1 `6122764f…4036` 2204, 2 `3c70bbbe…f358` 2236, 3
`10933c31…c7e4` 2186, 4 `b22273fd…4067` 2615, 5 = 2, each differing only by `usage` and its `$defs`
in the two terminal tools. Pinned edits W3.4-PA1 to PA13, all in tests/test_retries_and_ceilings.py
and tests/test_brain_exchange.py: :9-11 and :20-22 docstrings (PA11); :476-478 comment (PA13);
:567-568, the rename to `test_a_reset_mid_stream_is_counted` (PA9); :573 (PA1); :580-581 comment
(PA10); :585-586 (PA2, PA3); :948-949 (PA4); :1191 (PA5); test_brain_exchange.py :379 (PA6),
:414-417 comment (PA12), :422 (PA7), :425 (PA8). Mutants W3.4-MA1 to MA15, each red on a scratch
copy of its commit's tree. Docs read 17 Nov 2026: rate-limits, streaming, errors. Process: no
subagent or workflow; one advisor call at A1, none after (Darie: every check inside one session). No
live run was made. 605 tests pass at `7d18078` (516 at `9106c23`): the new
tests/test_spend_and_boundary.py (89). Open: W3.1-X9 (a retried stream's ThinkingDeltas repeat in
the feed); the network environment hardening (the SDK client reads proxies, `SSL_CERT_FILE`,
`SSLKEYLOGFILE` and OTel headers from the environment); W3.3-F2; W3.2-X16, narrowed (the bound
still covers only the calls the log counts: a count that does not read, a status error, an
envelope-invalid body and a stream that fails before `message_start` stay uncounted, and output
after the last frame received is not counted, INFERRED); the attempts that end at `<loop>` with no
exchange (a non-network `APIConnectionError` cause, a failing sink write); SSE line endings,
UNVERIFIED; the aiosqlite `PytestUnhandledThreadExceptionWarning` (tests/test_stage5_gate.py); Jsdk,
parked; **W3.4-D1** (an environment item, Darie's: with `int_max_str_digits` lowered below 4300 by
`PYTHONINTMAXSTRDIGITS` or `-X`, a plain-path int from that limit to 4300 digits ends `<loop>`, at
both count messages and `assistant_content`'s `json.dumps`, because pydantic's parser ignores the
lowered limit while `repr` enforces it; the default limit is typed on every path; a whole fix is an
environment policy, for example refusing to start below 4300); **W3.4-D2** (a value nested about
74,800 levels or more, in a field the API sends as a string, ends `<loop>` on the stream path at its
`str()` and `repr()` sites: the delta text fields, `stop_reason` in the refusal messages, the error
frame's type and the count messages; eight of the nine predate W3.4; the plain path refuses depth
past about 200). For Darie: keeping a whole turn despite a reset after `message_stop` (today
counted, then retried; a W4 question), and a `max iterations` line in the RV14 note (that abort
closes the same way, `loop._drive`). *Next: W3.4b (the smoke harnesses, the `capture_prey` cancel
edge, the hygiene and docs backlog) and the live daemon hunt.*
**▶ W3.4b · Smoke harnesses, capture atomicity, hygiene and the docs backlog – ✅ done on branch
`w3.4-harness-hygiene-docs` (`3f2fbcb`→`10c7f2e`, 2026-11-20), PR #13.** Offline: no API call of
any kind, no model change, no wire change (the five wire-check bodies are byte-identical to
`619e6ea`'s, the W3.4a F1 baselines, after every commit). Labels are W3.4's (cp files: this run's
checkpoint reports). The cp1 stop to rex-orchestrator was held by that session, undelivered, so
Darie answered in the worker's terminal on 20 Nov 2026: the recommended options of cp1, then
"decide on your own, autonomously, and do not ask me for confirmation". Forks: capture-1,
fixtures-1, telemetry-1; with them F8 d1 (a missing fixture dir refuses, never created),
`db_dir` as the temp-dir seam, and commit 8 with its mutant label MB11. **Capture** (`3f2fbcb`,
W3.1-K1, W3.2-X17): `CapturingTransport` passes the decoded body through as it arrives, captured
on the way, every header kept but `content-encoding` and `content-length`; the pre-flight passes
untouched; `captured` is a property. Reds: the tee read past the first error frame (`[1, 2] ==
[1]`) and dropped `retry-after: 3` (`[0.22…] == [3.0]`); MB1 (the body buffered again) and MB2
(`retry-after` dropped) each red. Live chunked or gzip streams through the tee are UNVERIFIED: only
a paid smoke exercises them. **Fixtures** (`4126b89`): both harnesses write what they captured in a
`finally`, before the reporter, a cancelled hunt naming its directory after its fresh DB's one
run. Reds: a cancel at call two, a 502 in HTML (hunt_smoke's reporter) and a frame that is not
JSON (hunt_smoke_thinking's) each lost every fixture (`[] == [...]`); MB3 (the write only on
success) red twice. The reporter can still raise after the write. **smoke.py** (`470d78b`, F8 c to
f): the paid path needs `REXHUNTER_BRAIN=live` (`--count-only` the key only); a transport error at
the pre-flight, the paid call or its body read is a typed exit; a failing unlink no longer masks
the error (c); a missing fixture dir refuses at $0 (d); any `OSError` reserving is the `[fixture]`
exit (e); the UTC name is pinned under a UTC+14 process zone, killing the `astimezone()` survivor
that passed under `TZ=UTC` (f). Reds: 7; MB4 (the guard removed) 1, MB5 (`APIConnectionError`
escaping) 4. F8 (a) and (b) stay accepted limits, untested. **capture_prey** (`9806ae0`): VERIFIED
(it was INFERRED): a cancel on its first INSERT, then `run_hunt`'s `finish_run` commit, left a
`PreyCapturedEvent` and no prey row, and so did a failed prey INSERT followed by the `<loop>`
ErrorEvent's commit (found here). It now rolls back on any BaseException; reds `(1, 0, …) == (0, 0,
…)` on both paths, held by a progress handler; MB6 red twice. **Temp dirs** (`33c6eb2`):
`run_live_hunt(db_dir=)`, set to `tmp_path` by the offline tests, with an autouse `mkdtemp` guard
(red twice before the seam); `rexhunter-think-*` 398 → 398 across a suite run (two more per run
before); MB7 red twice; the paid path keeps the system temp dir. **Pins** (`319f097`): a launch at
exactly the daemon ceiling is refused (W3.2-R2-M; the `>` mutant MB8 passed all 605 tests before);
the live daemon brain's request carries `display: "summarized"` (MB9 red 3, two of them the replay
literals; on Sonnet 5.5 the default is "omitted", the thinking docs, read 19 Nov 2026); the six
replays of recorded hunts register `stub.sniff`'s docstring, the description every live run sent
(6 reds before, MB10 red); the stage-1 gate's pipe closes in a `with` block (F12/R9; 0
ResourceWarnings under `-W always::ResourceWarning`, 2 before). **Chore** (`be93f4e`, F11):
`.hypothesis/` in `.gitignore`; `actions/checkout@d23441a…` (`# v6.1.0`, the commit `v6` points at,
so no bump; v7.0.1 exists, Darie's); fastapi telemetry pinned off and tested (inert today: only
`opentelemetry-api` is installed). **The aiosqlite warning** (`0c5d443`): CLOSED. A cancel inside
`db.connect` after `aiosqlite.connect()` leaked the connection, and aiosqlite's `__del__` later
stopped its worker on a closed event loop. Bisected to test_stage4_gate.py's crash-sweep test (5
warnings in 20 runs with stage 5; 0 in 20 after; 0 in 6 full suite runs); `db.connect` closes the
connection on any BaseException in its bootstrap; on-demand red, the worker thread alive after the
cancel; MB11 red. **Docs** (`10c7f2e`): the Stack lines on constrained decoding and the config
POST mark what is not built; a pointer on the W3.1 entry's stop-reason sentence; five
p1-walkthrough citations; the four `loop.py:NN` citations name `loop._run_tool`. Test edits:
PB1 (test_smoke_offline.py:315, the transport row now expects `SystemExit`, with its comment),
PB2 (:376, `REXHUNTER_BRAIN=live`), PB3 (test_hunt_smoke_thinking_offline.py:7-9 docstring), PB4
(its three calls gain `db_dir=tmp_path`), PB5 (the six replays' `sniff`), PB6
(test_stage1_gate.py's fixture), PB7 (test_view.py:48, :221, test_viewstate.py:29 citations),
PB8 (comments on the `assert` lines at test_smoke_offline.py:85 and test_stage_2c.py:699, their
expressions unchanged). 633 tests pass at `10c7f2e` (605 at `619e6ea`): the new
tests/test_smoke_harnesses.py (7) and tests/test_db_connect.py (1), and 20 more in six files. No
subagent, workflow or advisor call. Open: capture-2 (fixtures from the log's exchanges, W4); C10
(`.claude/hooks/guard-bash.sh:33-35` still says direct-to-main, Darie's); and from the W3.4a list
W3.1-X9, the network environment hardening, W3.3-F2, W3.2-X16 as narrowed, the `<loop>` attempts
with no exchange, SSE line endings, Jsdk, W3.4-D1, W3.4-D2 and its two questions for Darie. *Next:
the first live daemon hunt on Sonnet 5.5 (Darie's command), then W4.*
**▶ W3.4 Part C · The first live daemon hunt on Sonnet 5.5 – ✅ done (2026-11-20), PR #14.** On
`main` `dc4c8cf`, in Darie's terminal with the key set: the free pre-flight `PYTHONPATH=src uv run
python -m rexhunter.hunt_smoke_thinking --count-only`, then `REXHUNTER_BRAIN=live
REXHUNTER_DB=<live dir>/rex.db DAEMON_SPEND_CEILING_USD=0.05 COST_CEILING_USD=0.05 uv run uvicorn
--app-dir src rexhunter.server:app` (`MAX_ITERATIONS` unset: 50). A first attempt without the key
refused at $0 in both places, the pre-flight and the lifespan's `select_brain_for` (fail closed);
it left only an empty schema in the DB. The daemon was not stopped after its first run, so it ran
six `mock-gym` hunts, each launched 5 s after the last closed (21:37:29Z to 21:39:29Z), until the
launch gate refused the seventh: the whole-log fold $0.051306 against the $0.05 ceiling, $0.001306
over, inside the one-call-in-flight bound (W3.2-C1). Outcomes: five `needs_help`, one `completed`
with an empty catch (no prey). Per run: $0.010226, $0.006392, $0.006872, $0.010840, $0.006842,
$0.010134. 15 brain calls, each one attempt, status 200 and `stop_reason` `tool_use`: no retry, no
ErrorEvent, no error frame, no cut; 9 `sniff` calls; 191 ThinkingDeltas; 239 events. Call one of
every run: 1073 input and 59 output tokens, `[tool_use]` only (no thinking, as in W2.5), and its
request byte-identical to the wire check's body 2 (`3c70bbbe…f358`, 2236 B), so the offline
baseline is the live wire. Calls two and three each carried one summarized, signed thinking block
and sent the stored turns back; all were accepted. Every request's `hunt_complete` and
`needs_help` schemas carry no `usage` and no `$defs` (W3.3-F1, live). The stored stream bodies,
2357 to 9831 B, hold no CRLF: LF only, as received (`_received_lines` keeps the chunks), which
settles SSE line endings for what this run saw. DoD #5 on the live log: the six runs, rebuilt in
order on one fresh DB from their own BrainExchangeEvents (the same caps and the same $0.05 daemon
ceiling), give byte-identical requests (15 of 15), identical event payloads (239 of 239) and the
same outcomes; the rebuilt fold is $0.051306 and refuses a seventh launch. The DB copy read was
taken while the daemon idled (`PRAGMA integrity_check` ok). The DB stays outside the repo
(`~/dev/agent-reports/RexHunter/live-2026-11-20/rex.db`); making fixtures from it is Darie's.
Still unseen live: hunt_smoke's capture-1 tee, a retry, a cut stream and an error frame. *Next:
W4.*
**▶ W4a · No class docstrings in the terminal schemas, a live-hunt replay, small docs – ✅ done on
branch `w4-wire-fixture-docs` (`7c553a7`→`cb04b01`, 2026-11-20), PR #15.** Offline: no API call of
any kind, no model change; one approved wire change (`doc`). Labels are W4's (cp files: this run's
checkpoint reports). Darie's answers of 20 Nov 2026 to the planner's four questions, each the
recommended option: the docstrings out of the schema; a fixture from the live hunt; R10, `httpx`
to the dev group (W4b); the orchestrator answers the stops and merges, after a ping; A8 and A9
left as they are; "max iterations" in the RV14 note; pointers in the history lines; C10, a comment
in the hook. Forks chosen 20 Nov by rex-orchestrator under her delegation: doc-1, live-1. The
channel: a user-level `crossSessionInbound: hold` setting made the orchestrator's session hold every
inbound message (likely the W3.4b cause too), so the ping from `rex-w4` waited for Darie's approval
there; she approved it and removed the setting, the pong came back, and cp1 to cp3 arrived with no
hold. **doc**
(`7c553a7`): the class docstrings of `HuntComplete` and `NeedsHelp` (loop.py:180, :197), notes for
readers ("The outcome lives in runs (like P1) - no terminal event", "P2.2 ends the run cleanly"),
reached the model in every request as the top-level `description` of the `hunt_complete` and
`needs_help` input schemas. `build_tools` now drops that key after `_strip_titles`; the tool-level
descriptions, the properties and any field description stay. Wire (five bodies, a MockTransport
capture), the new baselines: 1 `bb2ef203…c24d` 1487 B, 2 `6b9e9a17…98a8` 1519, 3 `3f01481b…c293`
1469, 4 `08e8682c…fd31` 1898, 5 = 2; each 717 B shorter than at b7cf381 and equal to it, byte for
byte, with the two `"description"` spans cut. Reds at b7cf381: tests/test_terminal_schemas.py:26
and :65 (`'description'` still in the schema). Mutants W4-MW1 to MW3, 2, 1 and 1 red; MW3 (field
descriptions dropped too) goes red only through a stand-in model, as no terminal field has a
description. **live** (`12cb4b5`): `tests/fixtures/daemon_sonnet_5_5_2026-11-20/` keeps two of
Part C's six runs, one per outcome, `058dc53e…` (completed, an empty catch) and `5e555e12…`
(needs_help): each response's bytes as the daemon's log stored them (`call_0{1,2,3}.json`, 2372 to
6532 B), read from a copy of the live DB, byte-equal to the stored `raw_response`, with no secret
pattern and LF only. No request bytes are kept, so the fixture does not pin the wire.
tests/test_daemon_sonnet_5_5_hunt_replay.py (8) re-drives each run through the adapter on
`claude-sonnet-5-5` under the daemon's caps and reproduces its log (DoD #5 on live daemon data):
the outcome and the run's caps, the event types, the payloads other than the exchanges (a sha256
against the live log's), each exchange's status and response bytes, the relayed thinking (41 and
33 deltas), the usage and its fold ($0.010840, $0.010226), the tool calls, and each request's shape
and its echo of the stored turns. In a scratch check outside the suite, the replay on b7cf381
rebuilt all six live requests byte for byte; from `7c553a7` each is 717 B shorter and equal to the
live request less the two keys.
Mutants W4-MW4 (one response byte changed) 2 red, MW5 (the wrong model) 4 red. **Docs:** the
ADR:132 note gains a "max iterations" sentence (`0ee5252`, W3.2-R2-RV14); five history lines get a
pointer each, with no reflow (`cb04b01`: :145, :148, :159, :188, :784); and
`.claude/hooks/guard-bash.sh:33-35` states the PR rule, its code unchanged (C10). Test edits:
none. 644 tests pass at `cb04b01` (633 at b7cf381): tests/test_terminal_schemas.py (3) and the
replay (8). No subagent, workflow or advisor call. Open: the W3.4b entry's list less C10;
capture-2 was not chosen. *Next: W4b (the behaviour-preserving refactor).*
**▶ W4b · A behaviour-preserving refactor – ✅ done on branch `w4-refactor` (`fbf4fc3`→`89ed4a0`,
2026-11-20), PR #16.** No API call of any kind, no model change, no wire change (the five wire-check
bodies are byte-identical to the W4a baselines after every commit). The network was used once, in
B1's scratch probe: `uv run` fetched the locked wheels from PyPI into a scratch venv, and `uv lock`
fetched package metadata; nothing global was installed, no version moved, and the branch's lock was
resolved offline. Labels are W4's.
Forks chosen 20 Nov by rex-orchestrator under Darie's delegation: r1-a with characterisation tests
first, r2-a, r8-b; W4-R6 dropped. Each commit was applied byte for byte from a scratch chain of the
same steps on `git archive 71d31ad`, and each commit's tree equals its step's. **W4-R5**
(`fbf4fc3`): one `db.utcnow`; verdicts.py drops its copy. **W4-R4** (`8515467`):
`db.drive_to_done`, the shielded wait both shutdown cleanups ran. `run_hunt`'s `finish_run` waits
inside `suppress(Exception)`, the old `break`, then logs and re-raises the cancel; the job worker's
`conn.close` lets a failed close propagate, as before. **Tests** (`695f380`):
tests/test_paid_entrypoint_gates.py (6) pins the exact `SystemExit` message of smoke, hunt_smoke
and hunt_smoke_thinking with no key, and on the paid path without `REXHUNTER_BRAIN=live`, each
before any client or path is reached. Before, no test pinned the key exits or the hunts' refusals,
and smoke's refusal only by a substring. **W4-R1** (`0cff322`): `brain.paid_entry(before=, paid=)`
is the three mains' gate: the key, `--count-only`, then the `live` opt-in, in that order, every
message unchanged. In the two hunts the opt-in now runs before `asyncio.run`, not inside it.
**W4-R7** (`acf6df9`): `lazy from rexhunter import stub` (PEP 810) at the top of brain.py, in place
of the only function-level import in src. **W4-R2** (`a44534e`): `loop._attempts` (22 lines) is
the one retry loop of `_run_tool` and `_call_brain`. Every event order is unchanged, and every
pinned sequence passes unedited. One stored text changes: a failing attempt's `ErrorEvent.detail`
traceback now names `_attempts` (and `attempt` for the brain) where it named `_run_tool` or
`_call_brain`. The error, the exception line and the raw bytes are the same, and no test or
invariant covers frame names. **W4-R10** (`89ed4a0`): `httpx` moves to the dev group at 0.28.1 (no
module in src imports it; two tests do). uv.lock changes only in `rexhunter`'s own entries (2
insertions, 2 deletions, 39 packages, no version moved), resolved with `uv lock --offline`.
Dropped: **W4-R6**, as hub.py:31-32 raises on an empty env value at import while server.py's
`_env_int` and `_env_float` map it to the default, so one shared parser would change one of them;
**W4-R8**, as pyright 1.1.414's typeshed gives `frozendict` an `__init__(self)` with no other
parameter, so every non-empty `frozendict(...)` is an error under strict (7 errors on 5 forms). No
constant can change type without a `# type: ignore` or a pyright bump, which is Darie's. Mutants,
each on a `git archive` of its commit (the repo untouched):
- W4-MW6b (`utcnow` returns None): red through NOT NULL;
- W4-MW7b (the cleanup unshielded): 1 red, tests/test_scheduler.py:272;
- W4-MW8 (the opt-in dropped): 4 red, tests/test_smoke_offline.py:419 and the three refusal tests;
- W4-MW10 (the key check dropped): 3 red, tests/test_paid_entrypoint_gates.py:62;
- W4-MW9 (one retry fewer): 61 red.

Two mutants found gaps. W4-MW6 (`utcnow` returns "") turned nothing red: no test pins a
timestamp's value or format. W4-MW7 (a re-cancel re-raised) turned nothing red: the shield keeps the
write running, and the second-cancel test reads the outcome after it has landed. src grows from
4893 to 4905 lines: loop.py 632 → 647, brain.py 1277 → 1293, db.py 261 → 276, verdicts.py
252 → 242, smoke.py 229 → 221, hunt_smoke.py 252 → 244, hunt_smoke_thinking.py 201 → 193. Test
edits: none. 650 tests pass at `89ed4a0` (644 at 71d31ad). Wire: 1 `bb2ef203…c24d` 1487, 2
`6b9e9a17…98a8` 1519, 3 `3f01481b…c293` 1469, 4 `08e8682c…fd31` 1898, 5 = 2. No subagent, workflow
or advisor call. Open: the two gaps above, W4-R6 and W4-R8 as dropped, and the W4a entry's list.
*Next: Darie's.*
**▶ W5a · Every dependency and CI pin to its latest release – ✅ done on branch `w5-versions`
(`cd3a09a`→`c18ced2`, 2026-11-20), PR #17.** No API call of any kind, no model change, no request-body
change; the request headers differ only by the SDK's own version strings. Labels are W5's (cp
files: this run's checkpoint reports). Darie's request of 20 Nov 2026: every locked package to its
latest release, the direct floors raised to match, `actions/checkout` and uv in CI to their
latest. Forks chosen 20 Nov by rex-orchestrator under her delegation: pins-1 and F1-b (a test for
W5-F1). **Versions** (`cd3a09a`, `uv lock --upgrade` against PyPI on 20 Nov): anthropic 2.6.0 →
2.11.0, fastapi 0.162.2 → 0.165.0, pydantic 2.14.3 → 2.14.4, pydantic-core 2.50.4 → 2.50.5,
httpx2 and httpcore2 2.16.0 → 2.16.2, ruff 0.17.4 → 0.17.6, hypothesis 6.170.15 → 6.170.16,
annotated-doc 0.0.5 → 0.0.7; 39 packages before and after (fastapi 0.165.0 lists `anyio` itself,
already locked at 4.16.0). Already the latest: aiosqlite 0.22.1, uvicorn 0.54.0, certifi
2026.10.23, httpx 0.28.1, pyright 1.1.414, pytest 9.2.0. pins-1: the five direct floors in
pyproject.toml are the new versions (fastapi>=0.165.0, pydantic>=2.14.4, anthropic>=2.11.0,
ruff>=0.17.6, hypothesis>=6.170.16), so they name what the suite ran on; uv.lock's own entries
change in those five specifiers only. **CI** (`c18ced2`): `actions/checkout` v6.1.0 → v7.0.1 by
SHA (`3d3c42e5…90b1`; v7.0.0 blocks fork-PR checkouts under `pull_request_target` and
`workflow_run`, and this workflow runs on `push` and `pull_request`), uv 0.13.7 → 0.13.9;
setup-uv v10.3.3 is already the latest. **The SDK bump**, read in its changelog (2.7.0 to
2.11.0) and its source (2.6.0 against 2.11.0): `_client.py`, `_response.py`, `_streaming.py` and
`lib/streaming/_messages.py` are unchanged; the `%20` query-string fix in `_base_client.py`
touches no request of ours (none has a query); every error class the SDK maps is still an
`APIStatusError`. **W5-F1** (`751d0b6`): httpx2 2.16.1 "Return the response when a redirect has an
invalid `Location` header and redirects are not followed, instead of raising
`RemoteProtocolError`". A 307 whose `Location` does not parse was a retryable transport failure,
so a hunt with `retry_budget=2` sent the request three times; it is now one fatal `<brain>` error,
like any other redirect. The new `test_a_redirect_with_an_unparseable_location_is_one_fatal_error`
(tests/test_stage_2c.py, plain and streamed) was red on b04b942's lock (3 requests) and is green
on the new one. **W5-F2**: a 402 now raises the SDK's new `PaymentRequiredError`, so its stored
`ErrorEvent.error` names that class where it named `APIStatusError`; still fatal, one request; no
test pins class names. A correction: src imports `AsyncAPIResponse` from the SDK too (brain.py:43,
smoke.py:33), beside `anthropic.types.Message`; no private module. Wire (five bodies, a
MockTransport capture, with headers): the bodies are byte-identical to b04b942's (1
`bb2ef203…c24d` 1487, 2 `6b9e9a17…98a8` 1519, 3 `3f01481b…c293` 1469, 4 `08e8682c…fd31` 1898,
5 = 2); the headers differ in `user-agent` and `x-stainless-package-version` (2.6.0 → 2.11.0)
only. Not read: the ruff, hypothesis, annotated-doc and pydantic-core changelogs (UNVERIFIED).
Test edits: none. 652 tests pass at `c18ced2` (650 at b04b942). No subagent, workflow or advisor
call. *Next: the free `count_tokens` pre-flights on the new SDK (Darie's), then W5b.*
**▶ W5b · One smoke harness, the two W4 gaps tested, the hub's env knobs, a stale price row – ✅
done on branch `w5-refactor-cleanup` (`ce8f845`→`6f9ee02`, 2026-11-20), PR #18.** No API call
from this session, no model change, no wire change: after every commit the five wire-check bodies
are b04b942's and the headers 6c080ad's. Labels are W5's (cp files: this run's checkpoint
reports). **Part D** (Darie's terminal, on `6c080ad`, anthropic 2.11.0): the three free
`--count-only` pre-flights returned 200, `rexhunter.smoke` 659 input tokens, `rexhunter.hunt_smoke`
793 and `rexhunter.hunt_smoke_thinking` 794; no paid call. Darie's answers of 20 Nov 2026: one
smoke harness, a clean-up of the loose ends, tests for the W4 gaps. Forks chosen 20 Nov by
rex-orchestrator under her delegation: harness-1 with a characterisation commit first, and env-1.
**Commit 0** (`ce8f845`): nothing pinned what the thinking hunt sends (its thinking value, its
180 s client timeout) or either hunt's `--count-only` path. W5-MV4b, W5-MV5b, W5-MV6b and W5-MV8b
(the thinking pre-flight body on the floor, the adapter call without `THINKING`, `--count-only`
ignored, a 120 s timeout) turned nothing red on 6c080ad. The new tests/test_hunt_harness_shapes.py
(4) pins, per harness, that the pre-flight is the first request less `max_tokens` and `stream`, the
thinking value, `max_tokens`, `stream` and both requests' read timeout, and, per `main`, that
`--count-only` sends the pre-flight alone. On `ce8f845`: W5-MV4b 2 red, W5-MV5b 1, W5-MV6b 1,
W5-MV8b 1. **harness** (`8a8d3f6`): `hunt_smoke.run_capped_hunt` is the teed, capped,
persist-first hunt both modules ran, given each module's shape and its own pre-flight and reporter;
`hunt_smoke.run_main` is the shared main; `_hunt_body` and `count_tokens_preflight` take
`thinking=None` (the model's floor). hunt_smoke_thinking keeps its constants, its SSE reporter,
`count_tokens_preflight`, a `run_live_hunt` with the same seams and return, and `main`; both
`python -m` entrypoints are unchanged. Found on the way: tests/test_paid_entrypoint_gates.py
patches `count_tokens_preflight` and `run_live_hunt` by name in both modules, so each module passes
its own, looked up when it runs; and the plain path still calls `write_fixtures` with no
`fixture_dir`, since a caller's keyword would override a test's `functools.partial` and write into
tests/fixtures. Both hunts send, print and write what they did, byte for byte (four offline
scenarios, every request with its headers). 437 → 445 lines; six-line windows shared by the two
files 36 → 0. Mutants on `8a8d3f6`: W5-MV1 (the plain path passes `fixture_dir`) 2 red, W5-MV2
(fixtures only on success) 2, W5-MV3 (stream off) 4 and then a hang in
`test_a_cancelled_thinking_hunt_still_writes_what_it_captured` (it waits for a call two that never
comes; bounded at 150 s), and W5-MV4 to W5-MV8 1, 1, 2, 1 and 1, through commit 0's tests. **W4
gaps** (`2b15237`): tests/test_stored_timestamps.py (1) reads every column `db.utcnow` stamps
(runs, trajectory events, prey, pen events, jobs) as ISO 8601 with offset 0, equal to its own
`isoformat()`, inside the test's clock; a test added to tests/test_scheduler.py holds
`finish_run`, lands a second cancel and pins that the hunt task stays pending. On `2b15237`:
W4-MW6 1 red ("Invalid isoformat string: ''"), W4-MW7 1 (the task done), W5-MV9 (naive local
time) 1, W5-MV10 (a `Z` suffix) 1; each 0 red on 6c080ad. **env** (`9abaa13`, W4-R6's finding):
`src/rexhunter/config.py` holds `env_int` and `env_float`, server.py's two helpers moved there with
their bodies unchanged, and
hub.py reads its two knobs through them, so a set but empty `REXHUNTER_VIEWER_QUEUE_MAXSIZE` or
`REXHUNTER_HEARTBEAT_INTERVAL_S` takes its default (256, 15.0) where it made `import
rexhunter.hub` raise; hub.py importing server.py's helpers (env-2) is an import cycle in either
order (probed). tests/test_env_knobs.py (2) was red on `2b15237` with the two ValueErrors and is
green on `9abaa13`. **Price row** (`6f9ee02`): `claude-fable-5-1` leaves `cost.PRICE_PER_MTOK`,
with W5-PV1 (its tests/test_cost.py case); such a usage now prices at the fallback. Test edits:
W5-PV1 only (one parametrize case removed); every other test change is a new test. 659 tests pass
at `6f9ee02` (652 at 6c080ad): 656 after commit 0, 658 after the gap tests, 660 after env, 659
after W5-PV1. No subagent, workflow or advisor call. *Next: W5c (the Sonnet 5 purge).*
**▶ W5c · The Claude Sonnet 5 family removed, its mechanisms kept on Sonnet 5.5 – ✅ done on branch
`w5-purge-sonnet-5` (`9f3bbaf`→`1a64747`, 2026-11-20), PR #19.** No API call of any kind, no model
change, no wire change: after every commit the five wire-check bodies are b04b942's and the headers
6c080ad's. Labels are W5's (cp files: this run's checkpoint reports). Darie's answer of 20 Nov 2026:
remove Sonnet 5.0 entirely (the planner had recommended keeping it as history). Fork chosen 20 Nov
by rex-orchestrator under her delegation: purge-1, with the stream readers on recorded 5.5 bytes.
**Coverage first** (W5-MV11 to W5-MV27, each on a fresh copy of 5bdc54e): every removed replay kills
at least two mutants that tests staying after the purge also kill: test_hunt_replay W5-MV11 and
W5-MV12, test_thinking_hunt_replay W5-MV13 and W5-MV14, test_wire_bump_hunt_replay W5-MV12 and
W5-MV21, test_verbatim_turn_hunt_replay W5-MV16 and W5-MV22, test_daemon_stream_replay W5-MV23 and
W5-MV24 (it checked the recorded `/events` frames statically; SSE framing is test_hub's and
test_stage3_gate's), test_smoke_replay W5-MV15 and W5-MV26, and test_verbatim_turn.py's two recorded
tests W5-MV11 with W5-MV12 or W5-MV16. W5-MV27 (only the newest stored turn sent back) is red in
seven staying tests, the three-call Sonnet 5.5 replays among them. So no new port test; on
`fdb79eb`'s tree each pair is still red. **Ports** (`9f3bbaf` to `7bff49a`, one commit per reader):
the four tests that read a removed file now read kept Sonnet 5.5 bytes.
tests/test_stream_transport.py and the cut test of tests/test_cut_stream_guard.py read call two of
the W2.5 thinking-on hunt (`hunt_54590aec…/call_02.json`); the API pads its JSON before a closing
brace, so each marker stops short of it and occurs once, and the signature (1200 characters, its
sha256 pinned) and the 18 thinking deltas (the first "The tool only", the last two newlines) come
from a plain frame split, never the code under test; the whole assembled usage (the `message_start`
usage with the `message_delta` usage over it) is one literal. tests/test_smoke_offline.py and
tests/test_stage_2c.py's breaker read call one of the W2.5 thinking-off hunt
(`hunt_5b62bc48…/call_01.json`, 1743 in, 73 out). Each port's mutants stay red: W5-MV13, W5-MV15 and
W5-MV16 (stream transport); W5-MV13, W5-MV14, W5-MV16 and W5-MV19 (cut guard); W5-MV15 and W5-MV20
(smoke's `"xb"` reservation; this test is its only killer); W5-MV15, W5-MV18, W5-MV21 and W5-MV22
(breaker). **The id as data** (`e8e806a`, W5-PV6 to W5-PV13): `claude-sonnet-5-5` in eight test
files, every number unchanged ($2/$10 either way). **Removals** (`fdb79eb`): the twelve fixture
files, six replay files (36 tests), test_verbatim_turn.py's two recorded tests with their four
constants and the two helpers they left unused (W5-PV15), and the Sonnet 5 floor test. **src**
(`bb88e51`): the `claude-sonnet-5` rows of `cost.PRICE_PER_MTOK` and `brain.THINKING_FLOOR` go, with
test_thinking_floor.py's table (W5-PV14), and the comments name Sonnet 5.5 only;
`thinking_floor("claude-sonnet-5")` now raises ValueError, and such a usage prices at the fallback.
**Test prose** (`ff71acc`, W5-PV16): six lines that still named Sonnet 5 as current name Sonnet 5.5,
a test name among them. Test edits: W5-PV2 to W5-PV16 as pinned. 620 tests pass at `1a64747` (659 at
5bdc54e: 36 replay tests, 2 recorded tests and 1 floor test removed). No subagent, workflow or
advisor call. *Next: Darie's.*
**▶ P2.4a · Tool views, tool error bytes and retry-after – ✅ done on branch `p24-tool-seams`
(`83c8e74`→`85c4275`, 2026-11-21), PR #20.** The first of four parts of slice `P2.4`, the gym
board (Darie's design of 21 Nov 2026, D1 to D10): the seams its board tools need. No API call of
any kind, no model change, no wire change: after every commit the five wire-check bodies and a
dump of every request's headers are byte-identical to 72025e9's (1 `bb2ef203…c24d` 1487, 2
`6b9e9a17…98a8` 1519, 3 `3f01481b…c293` 1469, 4 `08e8682c…fd31` 1898, 5 = 2; headers
`7513b4dd…59a2`). Fork chosen 21 Nov by rex-orchestrator under her delegation: P24-view, view-1.
**Retry-after reader** (`83c8e74`): `brain._retry_after` becomes `loop.parse_retry_after`, its
body unchanged; brain imports it. **Views** (`a82d5d1`): `ToolRegistry.tool(fn, *,
view=default_view)`; a view (`tools.ToolView`) is a pure function of a result's stored request
and response bytes. `brain.project_messages(territory, context, registry=None)` renders each
`ToolResultEvent` through its tool's view, again from the log on every call, and the adapter
passes its registry. `default_view` decodes UTF-8 with any invalid byte escaped (`\xe9`), so a
UTF-8 result renders exactly as `.decode()` did, and one that is not UTF-8 no longer ends the
run: on 72025e9 the planner's probe (every call answers the same `tool_use`, the tool returns a
lone 0xE9) ended `aborted`, "unhandled exception in loop", after 1 request; now it runs to "max
iterations" after 3. **Tool errors** (`85c4275`): `ToolError(Exception)` carries `raw_response`,
`RetryableToolError(ToolError)` adds `retry_after`, and `FatalToolError(ToolError)` is the
explicit fatal one; `repr` is unchanged, so every stored `error` string stays the same, and
`classify` is unchanged. `_run_tool` stores the bytes on the attempt's ErrorEvent (invariant 6)
and waits at least the `retry_after` before the retry, cut to `RETRY_AFTER_CAP_S`. The new
tests/test_tool_seams.py (8): on 72025e9, 7 red and the guard
`test_a_tool_without_a_view_projects_as_today` green. Mutants, each on a `git archive` of its
commit: P24-MP1 (`parse_retry_after` accepts a negative) 1 red, P24-MP2 (the registry ignored) 1,
P24-MP3 (a strict decode) 1, P24-MP4 (no tool `retry_after`) 2, P24-MP5 (no bytes on the
ErrorEvent) 3. Test edits: none. 628 tests pass at `85c4275` (620 at 72025e9). No subagent,
workflow or advisor call. Open: a view that raises ends its run at the `<loop>` backstop
(INFERRED, untested). *Next: P2.4b (catch by reference).*
**▶ P2.4b · Catch by reference – ✅ done on branch `p24-catch-by-reference`
(`687a6ec`→`4b784c6`, 2026-11-21), PR #21.** The second part of slice `P2.4` (D3 to D6, and the
Pillar 4 reconciliation note in the ADR). No API call of any kind, no model change; one planned
wire change, `hunt_complete`'s `input_schema` only (with that schema cut, every wire-check body
equals 72025e9's), so the new baselines are 1 `9a55cae7…5a88` 1794 B, 2 `761995a6…b3ef` 1826, 3
`95bd6597…34d1` 1776, 4 `bb8870fe…f8e4` 2205, 5 = 2, and the headers differ only in
`content-length`. Forks chosen 21 Nov by rex-orchestrator under her delegation: P24-ref-home
ref-1, P24-defs-doc defs-1, P24-repoint repoint-1. **Events** (`687a6ec`): `PostingRef(board,
posting_id)` in events.py, `extra="forbid"` and frozen; `PreyCapturedEvent` gains `board` and
`posting_id`, "" by default, so every older capture decodes. **db** (`ffb5a32`): `prey` gains
`board` and `posting_id` (the column-ensure adds them to an older file) and a partial unique index
on them where `board IS NOT NULL`; `capture_prey(..., raw_posting, board, posting_id)` rolls a
capture back on that index and returns the id of the row already holding the posting, so a posting
is penned once, in any status, and the index decides a race between two hunts. **loop**
(`f0cda32`): `HuntComplete.catch: list[PostingRef]`, with a field description; `_capture_catch`
pens each distinct reference, in order, that the run's own results of a posting-source tool hold
(`ToolRegistry.tool(..., posting_source=True)`, its signature checked at registration), the latest
read giving the bytes; an unresolved reference appends `ErrorEvent(tool="<capture>")` and the run
completes; `project_messages` skips `<capture>`; `build_tools` drops the class docstring of each
`$defs` entry; the stub's catch is empty, so the stub daemon pens nothing until P2.4d. **view**
(`2883c63`): `PreyCapturedEvent.label`, "title – location (board)" from the Greenhouse or Lever
shape of `raw_posting`, or the bytes decoded when there is no board or no title; `prey.posting`,
the snapshot and the pen card all hold it. The new tests/test_catch_by_reference.py (20): on
da5a3a2, 19 red and the guard `test_a_capture_event_from_before_p2_4_still_decodes` green.
Mutants, each on a `git archive` of its commit: P24-MP6 1 red, P24-MP7 44, P24-MP8 1, P24-MP9 5,
P24-MP10 1, P24-MP11 1, P24-MP12 1, P24-MP13 2, P24-MP14 1, P24-MP15 1, P24-MP16 1, P24-MP17 3.
Test edits: P24-PP1 to P24-PP18 as pinned (eight `capture_prey` call sites pass bytes; the tests
that caught strings read a posting and catch it by reference, or send an empty catch; four
`assert` lines and one expected sequence follow the new shapes). 648 tests pass at `2883c63` (628
at da5a3a2). No subagent, workflow or advisor call. Found, pre-existing, Darie's: a cancel during a
`<loop>` ErrorEvent write leaves its run `outcome IS NULL` until the boot sweep; a red
`test_capture_prey_is_atomic` leaks its connection and pytest never exits. *Next: P2.4c (the
gym).*
**▶ P2.4c · The gym board – ✅ done on branch `p24-gym` (`c997d7d`→`88644c3`, 2026-11-22), PR #22.**
The third part of slice `P2.4` (D1, D2, D7, D8, D10, and the rest of the approved ADR text: the
Pillar 2 reconciliation note, the accepted-limits row, the build-sequence row and paragraph, DoD
#2's gym clause). No API call of any kind, no model change; one new request, the gym's. After every
commit the five wire-check bodies and their headers are byte-identical to b6f244f's (1
`9a55cae7…5a88` 1794 B, 2 `761995a6…b3ef` 1826, 3 `95bd6597…34d1` 1776, 4 `bb8870fe…f8e4` 2205, 5 =
2); body 6, the first request of a gym hunt (`gym-greenhouse`, the plain path, the gym registry,
prompt and seed, `HUNT_MAX_TOKENS`), is `5f414941…e7a8` 2409 B, with body 1's headers but
`content-length`. Forks chosen 22 Nov by rex-orchestrator under her delegation: P24-profile
profile-1, and a yes on X1. **httpx2** (`c997d7d`, D8): `httpx2>=2.16.2` in
`[project] dependencies`; uv.lock gains two lines in `rexhunter`'s own entry, 39 packages, no
version moved. **Gym** (`bf9284c`): `board.gym.build_gym` serves Greenhouse's job list and job and
Lever's posting list and posting in-process as a FastAPI app, GET routes only (any other method 405,
an unknown path or posting 404), in the shapes of the docs read 21 Nov 2026. A board's `HazardPlan`
injects drift (an added, renamed or retyped field, a renamed envelope), a storm counted per gym
instance (`storm_status`, the `retry-after` value as given), mojibake (invalid UTF-8, double-encoded
text, a BOM) and paging traps (`ignore_skip`, `exact_multiple`, a lying `meta.total`); a plan its
board's shape cannot carry is refused at build. `board.catalogue`: six boards, one territory each
(D2), companies invented, half prey and half decoys; no route serves the `planted` mark. Not served,
as the docs read give no value type: Greenhouse `departments` and `offices`, Lever
`categories.allLocations`, `lists` and `additional`. **Client and adapters** (`caf8709`):
`BoardClient` exposes `get` alone (invariant 4) over an injected transport with no default, follows
no redirect and reads nothing from the environment; a 429, a 5xx or a transport failure is retryable
with the body and the board's `retry-after`, any other status but 200 fatal with its body.
`board.adapters`: the documented paths (each segment quoted), strict `utf-8-sig`, the design's
`Strict*` wire models (the fields `events._posting_title` reads), and the typed `PostingPage` and
`Posting` (a Greenhouse description has its entities decoded and its tags stripped; either shape's
has its whitespace collapsed and is cut at `DESCRIPTION_CAP`). **Tools** (`be1ea73`):
`board.tools.build_registry(client, boards)` registers `list_postings(board, page)` (page 1 to
`MAX_PAGES`; a Greenhouse page is sliced from its one list and has a `next_page` while the list
holds more, a Lever page asks `skip` and `limit` and has one when it is full, and neither offers a
page past `MAX_PAGES`) and `read_posting(board, posting_id)`, the first real posting source. One GET
per call; an unknown board is fatal before any request, and a read that answers another posting is
fatal. Each view renders the stored bytes as typed JSON, and `UNREADABLE`, a fixed text, for bytes
it cannot parse. X1: the registry reads `Annotated` metadata
(`get_type_hints(fn, include_extras=True)`, tools/__init__.py:76), so the page bound reaches the
schema and the validator; at b6f244f page 0 and 11 validated. **Prompt** (`88644c3`, profile-1):
`adapter_brain_for(..., system=, seed=)` and `project_messages(..., *, seed=)`, defaulting to
`HUNT_SYSTEM_PROMPT` and `_seed_directive`, both unchanged; `board.tools.GYM_SYSTEM_PROMPT` and
`gym_seed` name the board tools. The new tests, each red on its parent (`ModuleNotFoundError`, or
`ImportError` on `GYM_SYSTEM_PROMPT` with the guard green): tests/test_gym.py (14),
tests/test_board_client.py (22), tests/test_board_tools.py (28: the hazard table, DoD #2's gym
clause) and tests/test_gym_prompt.py (2). Mutants, each on a `git archive` of its commit: P24-MP18 2
red, P24-MP19 2, P24-MP20 9, P24-MP21 1, P24-MP22 2, P24-MP23 1, P24-MP24 2, P24-MP25 6, P24-MP26 9,
P24-MP27 1, P24-MP28 1, P24-MP31 1, P24-MP29 1, P24-MP30 1. Test edits: none. 714 tests pass at
`88644c3` (648 at b6f244f). No subagent, workflow or advisor call. *Next: P2.4d (the daemon hunts
the gym).*
**▶ P2.4d · The daemon hunts the gym – ✅ done on branch `p24-daemon` (`4fe37f5`→`02e5eed`,
2026-11-22), PR #23.** The fourth and last part of slice `P2.4` (D9 and D10; no ADR edit). No API
call of any kind, no model change. After every commit the six wire-check bodies and their headers
are byte-identical to 29ff561's (1 `9a55cae7…5a88` 1794 B, 2 `761995a6…b3ef` 1826, 3 `95bd6597…34d1`
1776, 4 `bb8870fe…f8e4` 2205, 5 = 2, 6 `5f414941…e7a8` 2409). The daemon's live first request is now
the gym's (D9): captured offline at a MockTransport with a dummy key and sent nowhere, it is
`6410c3d0…cca0` 2441 B, body 6 with `"stream": true` and `HUNT_THINKING`, with body 2's headers but
`content-length`. Forks chosen 22 Nov by rex-orchestrator under her delegation: P24-client-home
client-1, P24-storm-period storm-period-1, P24-baseline baseline-1. **Baseline** (`4fe37f5`):
`board.baseline.baseline_brain_for(boards)` is the stub daemon's brain on the gym: it lists page 1,
reads each posting whose title names `AI` as a word (in capitals) or "machine learning" (in any
case), and catches what it read; each decision is derived from the run's own log, so it holds no
state. On the default catalogue it pens no planted decoy, and misses three prey titles: "ML Platform
Engineer", "LLM Evaluation Engineer" and "Robot Learning Engineer". **Daemon** (`02e5eed`):
`stub.DEFAULT_SCHEDULE` is the six gym territories, each every 30 s. `daemon_config()` returns the
baseline and `gym_registry`, a factory (`stub.RegistryFor`), and builds no client; the lifespan
builds one `BoardClient` over `ASGITransport(build_gym(GYM_CATALOGUE))`, builds the registry from
it, closes it after the hunts drain or when the brain selection raises, and passes the gym prompt
and seed to `select_brain_for` (new `system=` and `seed=`, defaulting to the sniff hunt's).
`/viewstate` still reads the schedule only, and builds no client. The first `gym-storm` hunt after
each boot meets its storm. The new tests, each red on its parent: tests/test_baseline.py (15) and
tests/test_gym_daemon.py (4, through the real lifespan: the default schedule, the stub daemon
penning gym prey with no spend and closing its one board client, the live daemon sending the gym
prompt and tools, and `/viewstate` building no client). Test edits: P24-PP19 to P24-PP25 as pinned
(tests/test_daemon_wiring.py:311, :314, tests/test_server_lifespan.py:68, :70,
tests/test_stage4_gate.py:28, :82, :158): each fake `daemon_config` passes its registry through a
factory that ignores the client; without them 4 tests raised
`TypeError: 'ToolRegistry' object is not callable`; no `assert` changed. Mutants, each on a
`git archive` of its commit: P24-MP32 to P24-MP39, 1 red each. 733 tests pass at `02e5eed` (714 at
29ff561). No subagent, workflow or advisor call. Slice `P2.4` is done. *Next: Darie's choice; open
are the live adapters, park-and-persist on drift, extraction and strict mode, and eval tiers 2 and
3.*

- **`P1` · Persistence — ✅ done.** In-memory list → SQLite WAL log.
  *Gate (green, `tests/test_stage1_gate.py`):* `kill -9` mid-hunt → restart → all pre-kill
  events queryable; dangling `outcome IS NULL` runs marked `'crashed'` at boot.
- **`P2.1` · Typed events — ✅ done.** `events.py` (`SniffEvent`, the `TrajectoryEvent`
  union, `decode_event`) + the read/write validation boundary (`db.py` typed
  `append_event` / `read_events`). *Gate (green):* `tests/test_events.py`.
- **`P2.2` · Loop & tool harness — ✅ done.** Hand-rolled `run_hunt` loop, `@rex_tool`
  registry (one signature → schema + validator + handler), retryable-vs-fatal taxonomy with
  per-tool timeout + retry budget; stub brain (no LLM, no spend). *Gate (green,
  `tests/test_stage2_gate.py`):* a tool that raises / hangs past timeout / an unknown tool
  name → typed events + clean outcome, never an unhandled escape (ADR **DoD #2**).
- **`P2.3` · Hunt scheduler — ✅ done (wired).** `scheduler.py`: `run_hunts` (bounded
  `TaskGroup` + `Semaphore`, one connection per run) and `run_scheduler` (per-territory
  monotonic-clock deadlines, no stored schedule). Each hunt is a single writer per run
  (invariant 7), failures are isolated (one hunt's abort never cancels or corrupts a sibling),
  and graceful shutdown closes a cancelled run via `run_hunt`'s shielded cancel path. *Gate
  (green, `tests/test_invariant7.py` + `tests/test_scheduler.py`):* N concurrent hunts → seq
  collision-free + gapless per run (proven by a one-clause unscoped-`MAX` mutant), each
  raising/hanging/unknown-tool failure isolated under the cap, no escape from the group (ADR
  **DoD #2 under concurrency**). *Wired (`P2.3-wiring`):* `run_scheduler` runs in `server.py`'s
  lifespan driving a no-spend stub brain (`stub.py`); `rex_loop` deleted. *Lifespan gate
  (green, `tests/test_server_lifespan.py`):* booted through the real `lifespan_context`, ≥2
  concurrent hunts spawn on startup and shutdown leaves no run `outcome IS NULL`, no orphaned
  task, no leaked connection.
- **`P4` · Durable pause & HITL — ✅ done.** `verdicts.py`: the prey pen + Feast/Release/Amber
  machine. Capture rides `HuntComplete` (run-scoped `PreyCapturedEvent` + prey row, one txn);
  each verdict is a status-guarded, idempotent transition appending a `VerdictEvent` to the
  non-run-scoped `pen_events` log, with `prey.status` its projection (`fold` proves no drift); a
  FEAST atomically enqueues a `draft_pitch` job drained by `run_job_worker` (stub drafter, no
  LLM); `POST /verdict` is the only path a captured row can move (invariant 4). Park-and-persist
  deferred. *Gate (green, `tests/test_stage4_gate.py` + `tests/test_verdicts.py`):* restart
  through the real `lifespan_context` → prey survives, verdicts still apply, double-FEAST and
  replay-across-restart are no-ops (one event, one job ever), and the boot crash-sweep marks a
  dangling run `'crashed'` while leaving the committed prey untouched (ADR **DoD #4**, prey-pen
  clause).
- **▶ `P5` · Brain socket — in progress.** *Unit 1 (the edge boundary) — ✅ done (`020283e`):*
  `brain.py` `parse_decision` (raw provider bytes → typed `Decision`, invariant 3), the
  malformed→`ErrorEvent` path (invariant 6), `tool_use_id` correlation on
  `ToolCallEvent`/`ToolResultEvent`; offline, no-spend — the whole of DoD #5, gate
  `tests/test_stage5_gate.py`. *Unit 2a (provider adapter, offline half) – ✅ done (`edd4ec8`):*
  `adapter_brain_for` over **httpx** (since W2.0: over the Anthropic SDK in raw mode) wraps
  `parse_decision` around the Anthropic Messages API, presents
  `sniff`/`hunt_complete`/`needs_help` as derived tool schemas (D1), rejects multiple
  `tool_use` blocks; injected transport, **no live call** (contract gate
  `tests/test_brain_adapter.py`). *Unit 2b (the first paid call) — ✅ done:* one live smoke on
  `claude-sonnet-5` through the 2a adapter (free `count_tokens` pre-flight → one `messages` call →
  persist raw bytes → `parse_decision`) landed and parsed to `ToolCallDecision(tool="sniff")`,
  captured as `tests/fixtures/smoke_sonnet5.json` (removed in W5; invariant 6, a real adaptive-thinking sibling
  block); Sonnet 5 guards (no sampling params / `thinking` / prefill; since W2.5 on Sonnet 5.5 too, as `build_request_body`'s docstring lists them) + `title`-stripped schemas;
  hard one-call guard; `smoke.py` entrypoint. Offline gates `tests/test_smoke_offline.py` +
  `tests/test_smoke_replay.py` (removed in W5). *Unit 3 (streaming `ThinkingDelta` relay + signed-block replay) – ✅
  done, replay-gated (`c70f2f7`):* hand-rolled SSE `StreamAssembler` (no vendor SDK; since W2.0 it
  reads the SDK's raw stream, still hand-rolled), the write-ahead `ThinkingDelta` relay through the
  P3 hub, and `project_messages` echoing the verbatim signed thinking
  block; one gated live hunt (`claude-sonnet-5`, thinking on, $0.0187) proved call two accepted with
  the reconstructed signed-block turn, captured + offline-replayed (`tests/test_thinking_hunt_replay.py`, removed in W5).
  *Later units:* extraction/strict mode, the live ATS (Greenhouse/Lever) adapter.
- **`P3` · Streaming hub — ✅ done.** Per-viewer broadcast queues + `Last-Event-ID` resume; the
  prototype poll is retired and `/events` streams from the real in-process hub. *Gate (green,
  `tests/test_stage3_gate.py`):* two viewers render byte-identical feeds; a viewer closed for a full
  hunt reconnects via `Last-Event-ID` with zero gaps + zero duplicates (snapshot + catch-up +
  live-splice, monotonic-id dedup); a full-queue viewer is dropped without slowing the hunt (ADR
  **DoD #3**). Offline hub unit (`tests/test_hub.py`) proves the write-ahead order structurally: an
  envelope reaches a viewer only after a separate reader sees the committed row (inv 1).

**▶ P2.5a · The 26 Nov gym hunts as fixtures – ✅ done on branch `p25-fixtures` (`16e7b33`,
2026-11-26), PR #25.** The first part of slice `P2.5`, eval tier 2 (Darie's choice of 26 Nov;
P25-D9). No API call of any kind, no model change, nothing under src/. After the commit the seven
wire-check bodies and their headers are byte-identical to 4e1f717's (1 `9a55cae7…5a88` 1794 B, 2
`761995a6…b3ef` 1826, 3 `95bd6597…34d1` 1776, 4 `bb8870fe…f8e4` 2205, 5 = 2, 6 `5f414941…e7a8` 2409,
7 `6410c3d0…cca0` 2441). Fork chosen 26 Nov by rex-orchestrator under her delegation:
P25-fixture-req req-1. **The wave:** on 26 Nov 2026, 16:38:57 to 16:40:16 AEDT, the daemon hunted
the gym live on 4e1f717 (`REXHUNTER_BRAIN=live`, `claude-sonnet-5-5`, `COST_CEILING_USD=0.20`,
`DAEMON_SPEND_CEILING_USD=0.50`): 15 runs, 80 brain calls, all 200, $0.5164 at cost.py's rates.
**Fixtures** (`16e7b33`): `tests/fixtures/gym_sonnet_5_5_2026-11-26/` keeps the first run of each
territory, each brain call's response stream as the log stored it, read from a copy of the log
opened read-only and decoded through `events.decode_event`: 43 files, 153 249 B. gym-greenhouse,
gym-lever, gym-storm (two retryable 429s, then its list) and gym-mojibake read and caught four prey
each; gym-drift ended at its first list ("tool failure"); gym-pages listed pages 1 to 3, read 15
prey and no decoy, and reached its cost ceiling ($0.2081) before a catch. **Replay**
(tests/test_gym_sonnet_5_5_hunt_replay.py, 13 cases): re-driven through the adapter on its recorded
model, over a fresh in-process gym, each run reproduces its log: the outcome and the caps, every
event but the exchanges against a digest of the live payloads, each exchange's response bytes, the
storm's two 2 s waits and the pen. The digest leaves out `ErrorEvent.detail` (a traceback that names
its machine's paths) and `PreyCapturedEvent.prey_id` (a fresh uuid4); the test checks both by
behaviour. Each request is checked by its shape (req-1); on 4e1f717 all 43 were byte-identical to
the stored requests. Red on its parent: 13 failed, `FileNotFoundError`. Mutants, each on a
`git archive` export: P25-MP1 1 red, P25-MP2 1, P25-MP3 1, P25-MP4 4, P25-MP5 1, P25-MP6 5; P25-MP7
(one word of a tool description) stays green, req-1's known blind spot, which the wire check catches
(bodies 6 and 7 move). Test edits: none. 748 tests pass at `16e7b33` (735 at 4e1f717). No subagent,
workflow or advisor call. *Next: P2.5b (gym-mimic and the tier 2 score).*

**▶ P2.5b · gym-mimic and the tier 2 score – ✅ done on branch `p25-score` (`fc51319`→`e8ac439`,
2026-11-26), PR #26.** The second part of slice `P2.5` (P25-D3 to P25-D6). No API call of any kind,
no model change. After every commit the seven wire-check bodies and their headers are byte-identical
to 4e1f717's (1 `9a55cae7…5a88` 1794 B, 2 `761995a6…b3ef` 1826, 3 `95bd6597…34d1` 1776, 4
`bb8870fe…f8e4` 2205, 5 = 2, 6 `5f414941…e7a8` 2409, 7 `6410c3d0…cca0` 2441). Fork chosen 26 Nov by
rex-orchestrator under her delegation: P25-layout layout-1. **gym-mimic** (`fc51319`, P25-D3,
P25-D4): `board.catalogue.EVAL_BOARDS` and `EVAL_CATALOGUE` hold the eval's own board, a clean
Greenhouse board (Numbat Labs, `numbatlabs`, ids from 4004001), kept out of `DEFAULT_SCHEDULE` and
out of the daemon's gym, which still serves the six only; `GYM_BOARDS` and `GYM_CATALOGUE` are
unchanged. Two postings per cell: prey whose titles name AI or machine learning, prey whose titles
name neither, decoys whose titles name AI, decoys whose titles name machine learning. Each
description comes from `_postings`, so only its middle paragraph tells prey from decoy, and the
keyword baseline matches six of the eight titles, every decoy among them. **Score** (`e8ac439`,
P25-D5, P25-D6): `board.score` folds one run's typed events against `planted_marks`, the
`(board, posting_id)` table of prey and decoy marks built from the boards and catalogues, and stores
nothing (invariant 5). A posting is read when the run holds a successful `read_posting` result for
it and caught when it holds a `PreyCapturedEvent`; a listed-only posting is neither, and a posting
of another board is counted apart (`off_board`). A `RunScore` carries the outcome against the
expected one (gym-drift "aborted", "tool failure"; every other board "completed"), the prey on the
board, the prey and decoys read and caught, `<capture>` errors, calls, the cost (`cost.fold_cost`),
precision (None on an empty catch) and recall; `wave_total` gives the micro totals over the runs
expected to complete, and `score_log` scores a log through any connection, a read-only one included.
No pass threshold. The six recorded runs of 26 Nov score as pinned: gym-greenhouse, gym-lever,
gym-storm and gym-mojibake read and caught their four prey and no decoy (precision and recall 1.0);
gym-drift read nothing and met its expected outcome; gym-pages read 15 prey and no decoy and caught
nothing (precision undefined, recall 0, "cost ceiling", not the outcome expected). The baseline's
floor on gym-mimic: 2 prey and 4 decoys read and caught, 2 prey missed. The new tests, each red on
its parent (`ImportError` on `EVAL_BOARDS`, or `ModuleNotFoundError` on `rexhunter.board.score`):
tests/test_gym_mimic.py (2) and tests/test_board_score.py (11). Mutants, each on its own copy of a
`git archive` export: P25-MP8 7 red, P25-MP9 3, P25-MP10 1, P25-MP11 1, P25-MP12 6, P25-MP13 1,
P25-MP14 1, P25-MP15 3, P25-MP16 1, P25-MP17 8. Test edits: none. 761 tests pass at `e8ac439` (748
at 37344b4). No subagent, workflow or advisor call. *Next: P2.5c (the one-wave harness).*

**▶ P2.5c · The one-wave harness – ✅ done on branch `p25-wave` (`dfa25d1`→`309862d`, 2026-11-26),
PR #27.** The third and last part of slice `P2.5` (P25-D2, P25-D7, P25-D8, and the approved ADR
text: the accepted-limits row, the build-sequence row and paragraph, DoD #2's eval clause). No API
call of any kind, no model change. After every commit the seven wire-check bodies and their headers
are byte-identical to 4e1f717's (1 `9a55cae7…5a88` 1794 B, 2 `761995a6…b3ef` 1826, 3 `95bd6597…34d1`
1776, 4 `bb8870fe…f8e4` 2205, 5 = 2, 6 `5f414941…e7a8` 2409, 7 `6410c3d0…cca0` 2441). Two bodies are
new: 8, gym-greenhouse's count body under the wave's pre-flight, `16d7595d…c5bf` 2409 B (body 7
without `max_tokens` and `stream`), with body 3's headers but `content-length`; 9, gym-mimic's first
live request, `d17fc81e…bc98` 2431 B (body 7 but its seed), with body 2's headers but
`content-length`. Forks chosen 26 Nov by rex-orchestrator under her delegation: P25-preflight pre-1,
P25-table as drafted with its legend changed, P25-ro ro-3, P25-route route-1. **Pre-flight**
(`dfa25d1`, pre-1): `hunt_smoke._hunt_body` and `count_tokens_preflight` take `system` and `seed`,
defaulting to the sniff hunt's, so body 3 is unchanged by construction. **Harness and CLI**
(`309862d`, P25-D2, P25-D7, P25-D8):
`python -m rexhunter.eval_wave --db PATH [--count-only | --baseline]` refuses a PATH that exists, or
whose `-wal` or `-shm` exists, then hunts the six gym territories and gym-mimic once each through
`scheduler.run_hunts` (`stub.MAX_CONCURRENT`, 50 iterations, `RUN_CEILING_USD` 0.40 a run,
`WAVE_CEILING_USD` 0.75 the wave) on the in-process gym over `GYM_CATALOGUE | EVAL_CATALOGUE`, and
prints the score table and the spend. `--baseline` needs no key and builds no Anthropic client;
`--count-only` counts each territory's first body and sends no messages request; the paid wave is
`select_brain_for` with the gym prompt and seed, under `paid_entry`. Its parser takes no
abbreviation: the mode is read by its exact name, and a `--count` would have run the paid wave.
`python -m rexhunter.eval_score PATH` prints the table for an existing log through a read-only
connection, immutable when no `-wal` or `-shm` exists, so it leaves nothing beside the file, and
through the WAL when either does; a missing log is refused. The baseline wave's floor:
gym-greenhouse, gym-lever and gym-storm 3 prey caught, gym-mojibake 4, gym-pages 9 of 20, gym-drift
0, gym-mimic 2 prey and 4 decoys. Test edits: P25-PP1 to P25-PP3 as pinned
(tests/test_paid_entrypoint_gates.py:3-6, :16 and a row after :29: the docstring, the import and the
`ENTRYPOINTS` row for `eval_wave`); no `assert` changed. The new tests, each red on its parent but
the one that pins body 3: tests/test_gym_preflight.py (2, `TypeError`), tests/test_eval_wave.py (16,
`ImportError`), tests/test_eval_score.py (3, `ImportError`) and two gate cases. Mutants, each on its
own copy of a `git archive` export: P25-MP18 9 red, P25-MP19 6, P25-MP20 4, P25-MP21 5, P25-MP22 1,
P25-MP23 1, P25-MP24 1, P25-MP25 1, P25-MP26 2, P25-MP27 2, P25-MP28 1, P25-MP29 1, P25-MP30 1,
P25-MP31 2. **ADR** (`90fcf32`): the four approved insertions, verbatim. 784 tests pass at `309862d`
(761 at 3a69d3f). No subagent, workflow or advisor call. Slice `P2.5` is done. *Next: Darie's
choice; open are the live wave (paid, her terminal), the live adapters, park-and-persist on drift,
extraction and strict mode, and eval tier 3.*

**▶ P5.1a1 · Prompt caching, counted – ✅ done on branch `p51-cache` (`63b9862`→`cf1a236`,
2026-11-27), PR #28.** The first part of slice `P5.1`, live boards (Pillar 5, gate DoD #5's live
clause; Darie's choice of 27 Nov, P51-D1), whose Part A readies the spend guards before any adapter
exists: P51-D2, P51-D3 and P51-D6. No API call of any kind, no model change, no ADR edit. Fork
chosen 27 Nov by rex-orchestrator under her delegation: P51-preflight-cache pc-1. **Counting**
(`63b9862`, P51-D3): `UsageEvent` gains `cache_creation_input_tokens` and `cache_read_input_tokens`,
0 by default and left out of the stored payload at 0 (`exclude_if`), so a call that used no cache
stores the bytes it stored before; stored zeros turn both replays' log digests red (P51-MP7, 8
replay cases). `brain._read_usage` reads both under the check it gives the other two counts; an
absent or null cache count reads 0, while a null input or output count still refuses the turn.
`cost.cost_of` prices a cache write at 1.25 times the model's input price and a read at the model's
read multiplier (Sonnet 5.5 and Opus 5.5 0.05, Fable 5.2 0.025; the prompt-caching page as read for
the design on 27 Nov), and an unknown model's write and read at the fallback input price, $15/MTok.
A usage with no cache tokens folds to the same float as before, to the last bit. **Caching**
(`cf1a236`, P51-D2): `brain.PROMPT_CACHE`, `{"type": "ephemeral"}` at the top level (the default
5-minute lifetime, no `ttl`), is sent by `select_brain_for`'s live branch, the daemon's and the live
wave's brain, and by the wave's count pre-flight (pc-1); `adapter_brain_for`,
`hunt_smoke._hunt_body` and `count_tokens_preflight` take `prompt_cache`, off by default. **Wire:**
after both commits bodies 1 to 9 and their headers are byte-identical to `c030eec`'s (1
`9a55cae7…5a88` 1794 B, 2 `761995a6…b3ef` 1826, 3 `95bd6597…34d1` 1776, 4 `bb8870fe…f8e4` 2205, 5 =
2, 6 `5f414941…e7a8` 2409, 7 `6410c3d0…cca0` 2441, 8 `16d7595d…c5bf` 2409, 9 `d17fc81e…bc98` 2431),
each now pinned in the suite on its path. Three bodies are new, each its base with
`"cache_control":{"type":"ephemeral"}` after `model` and its base's headers but `content-length`:
10, the live first request on gym-greenhouse, `2ae0821a…2492` 2478 B (body 7's successor); 11,
gym-mimic's, `d0cd6ff6…a0a2` 2468 (body 9's); 12, the wave's count body, `457ddb66…8ab6` 2446 (body
8's). **Tests:** tests/test_prompt_cache.py (27, new) and five in tests/test_cost.py. Red on its
parent: commit 1's 21 on `c030eec` (`ValidationError`, `AttributeError`, `DID NOT RAISE`), commit
2's two new cases and the pinned lines tests/test_eval_wave.py:268 and :300 on `63b9862`
(`KeyError`, `TypeError`); the nine body pins are green on both parents by design. Test edits:
P51-PP1 to P51-PP5 as pinned (tests/test_eval_wave.py:36-40, :266, :269, :270 and :297-298: bodies
10, 11 and 12, and the field on every live and count request) and P51-PP6
(tests/test_spend_and_boundary.py:319, a comment). Mutants, each on its own `git archive` copy of
the commit that brings its code: P51-MP1 4 red, P51-MP2 3, P51-MP3 1, P51-MP4 2, P51-MP5 11, P51-MP6
2, P51-MP7 9, P51-MP8 2, P51-MP9 3, P51-MP10 8, P51-MP11 1, P51-MP12 1, P51-MP13 3, P51-MP14 1. 816
tests pass at `cf1a236` (784 at `c030eec`). No subagent, workflow or advisor call. *Next: P5.1a2
(the daemon's rolling day).*

**▶ P5.1a2 · The daemon's rolling day – ✅ done on branch `p51-window` (`5d9c6c5`, 2026-11-27), PR
#29.** The second part of slice `P5.1`'s Part A: P51-D4. No API call of any kind, no ADR edit, no
request body or header changed. Fork chosen 27 Nov by rex-orchestrator under Darie's delegation:
P51-clock ck-1. **The window** (`5d9c6c5`): `run_scheduler`, the daemon, folds only the UsageEvents
stored in the last `scheduler.DAEMON_SPEND_WINDOW` (24 h) at both of its spend gates, before each
launch and before every brain attempt, so spend a day old no longer holds it;
`DAEMON_SPEND_CEILING_USD` and its env knob are unchanged and now bound a rolling day.
`db.read_usage` takes an aware `since` and compares the stored `created_at` strings, which order as
the instants do (each is `utcnow()`'s ISO 8601 in UTC); a naive `since` raises. `run_scheduler`
takes an injectable `now` and builds the window's start once, as one callable (`daemon_spend_since`)
that `_bounded_hunt` and `run_hunt` both read, so the two gates cannot fold different windows.
`run_hunts`, the wave harness, passes none and folds the whole log, as `eval_score` does. **The
board:** `server.get_viewstate` injects the window, and `view.finalize` folds the daemon's spend
(`ViewState.spent_usd`, the HP bar and the HUD figure) over the UsageEvents stored at or after its
clock less the window, so the HUD figure is now the day's spend (`eval_score` gives the whole
log's); each run's own spend stays whole, and without the window the view folds as before. **Wire:**
bodies 1 to 12 and their headers byte-identical to `88e5d95`'s. **Tests:**
tests/test_spend_window.py (8, new), seven of them red on `b599f7f` (`TypeError` on the new
parameters; the board's HUD at `$2.0200`), the wave pin green there by design. Test edit: P51-PP7
(tests/test_retries_and_ceilings.py:1227 and :1233, a non-assert edit: `_HeldRead` forwards keyword
arguments). Mutants, each on its own `git archive` copy of `5d9c6c5`: P51-MP15 2 red, P51-MP16 2,
P51-MP17 2, P51-MP18 1, P51-MP19 2, P51-MP20 1, P51-MP21 3, P51-MP22 1, P51-MP23 2, P51-MP24 1,
P51-MP25 2, P51-MP26 1, P51-MP27 1. 824 tests pass at `5d9c6c5` (816 at `b599f7f`). No subagent,
workflow or advisor call. *Next: P5.1a3 (the wrap-up notice).*

**▶ P5.1a3 · The wrap-up notice – ✅ done on branch `p51-wrapup` (`c222f45`, 2026-11-27), PR #30.**
The third part of slice `P5.1`'s Part A, which it completes: P51-D5. No API call of any kind, no ADR
edit, no header changed; the one request change is D5's text block, in a request after a notice.
Forks chosen 27 Nov by rex-orchestrator under Darie's delegation: P51-event-shape es-1, P51-column
col-1. **The notice** (`c222f45`): with `run_hunt`'s `wrap_up` setting, `loop._drive` appends one
`WrapUpNoticeEvent` (`text`, and `reason` "cost" or "iterations") before the brain call that should
be the run's last: when the run's spend plus `WRAP_UP_FACTOR` (2) times its last call's cost reaches
its `cost_ceiling_usd`, or when the call is its last iteration. A notice already in the log stops a
second, so it comes at most once a run; the text is Darie's, verbatim (`loop.WRAP_UP_TEXT`), and the
event stores it. A run whose model goes on still aborts at its ceiling, as before. **The
projection:** `db.CONTEXT_TYPES` gains `wrap_up_notice`, and `brain.project_messages` joins the
notice's stored text to the user turn it follows as a text block after the `tool_result`, so every
later request repeats the same bytes up to it; when a run's first call is its last, the seed turn
becomes the seed's text block and the notice's. The view folds the notice to nothing. **The
setting:** off by default and recorded write-once on the new `runs.wrap_up` (1 or 0; NULL on older
rows, by the column-ensure); the daemon and the live wave turn it on exactly when `select_brain_for`
gives them the live brain (`client is not None`), so the stub daemon runs as before; with the
setting off, every recorded run replays unchanged. **Wire:** bodies 1 to 12 and their headers
byte-identical to `88e5d95`'s. **Tests:** tests/test_wrap_up.py (13, new). On `bf16fea` the module
fails at collection (`ImportError` on `WrapUpNoticeEvent`), so each case's red was shown on
`bf16fea` plus the bare event class and `WRAP_UP_TEXT`: 13 failed (`TypeError` on `wrap_up`, `no
such column: wrap_up`, the view's `assert_never`, `CONTEXT_TYPES`, `KeyError: 'wrap_up'`). The four
replay files pass with no edit. Test edits: P51-PP8 (tests/test_context_read.py:110, :113-114 and
:171: the context types gain the notice's, the test renamed from its four events, two comments) and
P51-PP9 (tests/test_scheduler.py:413-425: the `runs` columns gain `wrap_up`). Mutants, each on its
own `git archive` copy of `c222f45`: P51-MP28 2 red, P51-MP29 2, P51-MP30 6 (five of them existing
tests, three replays among them), P51-MP31 4, P51-MP32 4, P51-MP33 2, P51-MP34 3, P51-MP35 4,
P51-MP36 7, P51-MP37 1, P51-MP38 1, P51-MP39 1, P51-MP40 2, P51-MP41 1, P51-MP42 1. 837 tests pass
at `c222f45` (824 at `bf16fea`). No subagent, workflow or advisor call. *Part A is done. Next: Part
B, the live Greenhouse and Lever adapters.*

**▶ P5.1b1 · Live boards, the board side – ✅ done on branch `p51-boards` (`b79be42`→`fdb8a02`,
2026-11-28), PR #31.** The first part of slice `P5.1`'s Part B: P51B-E1, E2, E7 and E8. No API call
or network request of any kind, no ADR edit, no request body or header changed, no daemon wired to
the live boards yet. Forks chosen 28 Nov by rex-orchestrator under Darie's delegation:
P51B-live-shape ls-1d, P51B-allow-site as-1 (its check also refusing userinfo and a port other than
443), P51B-lever-view lv-1. **The allowlist** (`b79be42`, P51B-E1 and E2): `board.live` holds
`LIVE_HOSTS` (boards-api.greenhouse.io, api.lever.co and api.eu.lever.co), `LIVE_BOARDS` (empty:
Darie has named no board) and `live_client`, a `BoardClient` over the transport its caller passes,
with `allowed_hosts=LIVE_HOSTS`. The transport has no default, as no board client's has; P5.1b2's
daemon passes `brain.live_transport()`, so every network transport in src/ is still built in
brain.py (tests/test_brain_adapter.py:311-320) and the live boards verify against the brain's trust
store, where the planner's `httpx2.AsyncHTTPTransport()` would have trusted the macOS system store.
With `allowed_hosts` set, `BoardClient.get` refuses a URL whose scheme is not https, whose host is
not in the set, or that carries userinfo or a port other than 443 (httpx2 reads https's 443 as no
port), with a `FatalToolError` raised before any request, so a refusal is never retried. The error
names the scheme, the host and a non-default port, and says "with userinfo" without writing it,
since it is stored in the log. The gym client sets none and sends what it sent before. A test pins
every `LIVE_BOARDS` entry: keyed by its name, over https, on an allowlisted host of its own shape,
with a bare `base_url`. **The views** (`fdb8a02`, P51B-E7 and E8): a Lever posting's view adds,
after `descriptionPlain`, each `lists` entry (its `text`, a newline, its `content` as plain text)
and then `additionalPlain`, joined by blank lines and cut at `DESCRIPTION_CAP`; `_description` folds
the breaks into single spaces, so the view stays one line, as Greenhouse's is. Both fields are
optional at the strict boundary: absent, null or empty they add nothing, and a retyped one fails it.
Greenhouse `content` is unescaped twice before its tags are stripped, which is "until stable, at
most twice", since a pass over stable text changes nothing: content escaped twice, as the docs'
example reads, now reads as text, and a third level stays as text. Single-escaped content whose text
shows markup now loses it: a posting whose text reads `List<String>` is shown as `List`. The gym has
none. A variant that keeps today's text there, a second unescape only when the first leaves no tag,
is open with Darie (P51B-O2). The gym is unchanged. **Wire:** bodies 1 to 12 and their headers
byte-identical to `251c4a5`'s; every gym posting view byte-identical, pinned by digest (the 26 Nov
replay pins each request's shape and assistant turns, not its tool results). **Tests:**
tests/test_live_boards.py (25, new): on `251c4a5` a collection error (`ModuleNotFoundError`), and on
a tree with the bare names 17 red (`DID NOT RAISE FatalToolError`), 8 green by design (the
allowlist's value, the GETs that reach it, no redirect, the empty board list).
tests/test_board_views.py (17, new): 10 red on `b79be42` (`DID NOT RAISE ValidationError`, the
lists, the cap and the escaped views), 7 green by design (absent or empty fields, the two gym
digests). Test edit: P51B-PP1 (tests/test_board_client.py:128, a non-assert input line:
`workplaceType`, not `lists`, is the field the boundary does not model). Mutants, each on its own
`git archive` copy of the commit that brings its code: P51B-MP1 17 red, P51B-MP2 3, P51B-MP3 17,
P51B-MP4 2, P51B-MP5 3, P51B-MP6 2, P51B-MP7 1, P51B-MP8 17, P51B-MP9 4, P51B-MP10 1, P51B-MP11 1,
P51B-MP12 1, P51B-MP13 2, P51B-MP14 2, P51B-MP15 4, P51B-MP16 9, P51B-MP17 1, P51B-MP18 1, P51B-MP19
2, P51B-MP20 17, P51B-MP21 2, P51B-MP22 1. 879 tests pass at `fdb8a02` (837 at `251c4a5`). No
subagent, workflow or advisor call. *Next: P5.1b2 (the daemon side and the ADR text).*

**▶ P5.1b2 · Live boards, the daemon side – ✅ done on branch `p51-live` (`99b798d`, 2026-11-28), PR
#32.** The second part of slice `P5.1`'s Part B, which completes the slice: P51B-E3, E4, E5 and E11.
No API call or network request of any kind; no request body or header changed. Fork chosen 28 Nov by
rex-orchestrator under Darie's delegation: P51B-deadline dl-1, with the first wait capped at the
interval, no sleep for a wait of 0, and an injectable `sleep`. **The board set** (`99b798d`, P51B-E3
and E5): `stub.boards_mode()` reads `REXHUNTER_BOARDS` as `REXHUNTER_BRAIN` is read: `gym` when
unset, `live`, and any other value, an empty one included, a `ValueError`; `live` with no board in
`LIVE_BOARDS` is a `RuntimeError`. The lifespan reads it before the boot sweep, so a refused start
opens no log. In live mode `daemon_config()` gives the live schedule, `dict.fromkeys(LIVE_BOARDS,
LIVE_INTERVAL)` at 24 h, the keyword baseline over the live boards as the stub brain and a registry
over them, and the lifespan builds one board client, `live_client(brain.live_transport())`, so every
network transport is still built in brain.py and verifies against its trust store; with
`REXHUNTER_BRAIN=live` the live brain hunts them with the gym's prompt and seed, which name no gym.
`/viewstate` shows the set's territories. A daemon hunts one set: its schedule, its registry and its
client are that set's. **The first deadline** (P51B-E4): `run_scheduler` reads each territory's
newest `runs.started_at` once, on its boot connection (`db.latest_run_start`), and each territory
first sleeps `scheduler.first_wait`: what is left of its interval since that start, by the injected
`now`, never more than the interval, and nothing when it has no run or that run began an interval or
more ago. Every later deadline is the monotonic clock's, as before, and nothing is stored (invariant
5). It holds for every schedule: a gym daemon restarted within 30 s of a hunt waits too. **ADR**
(`aa6ebbb`, P51B-E11): the `P5.1` row, its paragraph, DoD #5's live clause and the two
accepted-limits rows, verbatim. **Wire:** bodies 1 to 12 and their headers byte-identical to
`251c4a5`'s; the four replays pass with no edit. **Tests:** tests/test_live_daemon.py (12, new) and
tests/test_restart_deadline.py (3, new): on `5869c02` 14 red (`AttributeError` on the new names,
`DID NOT RAISE ValueError`, `DID NOT RAISE RuntimeError`, `TypeError` on `sleep`, and the gym hunted
in live mode), 1 green by design (no live board shares a gym name, the list being empty). Every test
that starts the daemon replaces `brain.live_transport` with a MockTransport. Test edit: P51B-PP2
(tests/test_stage4_gate.py:81, a comment: the restart waits the hour out). Mutants, each on its own
`git archive` copy of `99b798d`: P51B-MP23 12 red, P51B-MP24 2, P51B-MP25 1, P51B-MP26 1, P51B-MP27
1, P51B-MP28 1, P51B-MP29 4, P51B-MP30 5, P51B-MP31 4, P51B-MP32 2, P51B-MP33 1, P51B-MP34 1,
P51B-MP35 4. The one mutant that would build a live transport outside brain.py is not run, since a
lifespan test would send its request to the network; tests/test_brain_adapter.py:311-320 pins it
statically. 894 tests pass at `99b798d` (879 at `5869c02`). No subagent, workflow or advisor call.
*Slice `P5.1` is done. Next: Darie's; open are a board in `LIVE_BOARDS` and the first live GET (her
terminal), the Greenhouse unescape variant (P51B-O2), park-and-persist on drift, extraction and
strict mode, and eval tier 3.*

**▶ P5.1c · The connection leak and e8-b – ✅ done on branch `p51-hygiene` (`1653add`→`e63c065`,
2026-11-29), PR #33.** Two fixes after slice `P5.1`: the aiosqlite connection leak behind the 2
`PytestUnhandledThreadExceptionWarning`s the planner's Linux runs showed on `d623a89` (0 on the
Mac), and P51B-O2's e8-b, Darie's choice of 29 Nov. No API call or network request of any kind, no
ADR edit, no request body or header changed. Forks chosen 29 Nov by rex-orchestrator under Darie's
delegation: P51C-fw fw-1, P51C-tag-test tt-1, P51C-leak-red lr-1. **The leak** (`1653add`): a probe
on `d623a89` showed the daemon shutdown's one cancel landing inside `aiosqlite.connect` (db.py:118)
in the job worker in 10 of 10 runs of test_one_daemon_never_hunts_both_sets[live], and in three
more lifespan tests and now and then in the scheduler's territory loops. aiosqlite then drops the
connection, and its worker thread delivers the open's result to the event loop the test has closed;
on the Mac the worker delivered first, and with the open held 100 ms pytest reported the warning,
the thread allocated at verdicts.py:262 and db.py:118. `db.connect` now runs the open as a task of
its own under `asyncio.shield`: a cancel waits the open out and closes what it made through
`drive_to_done`, and the cancel then propagates; the bootstrap's close runs under `drive_to_done`
too, so a re-cancel cannot cut it short. On `1653add` the probe saw no cancel inside the open in 10
`[live]` runs and 3 suites, and the held open gave no warning in 3 runs. pyproject's
`filterwarnings` turns `PytestUnhandledThreadExceptionWarning` and
`PytestUnraisableExceptionWarning` into errors, so a leak of this class fails its test; it is the
one pyproject.toml edit Darie approved, and `uv.lock` is unchanged. **e8-b** (`e63c065`):
Greenhouse `content` is unescaped once, and a second time only when `_Text` saw no start or end tag
in the first pass's result; the tags are then stripped as before. Content escaped once keeps the
markup its text shows (`List<String> and a <b> tag`, `write &amp; for an ampersand`), as before
P5.1b1, and content escaped twice still reads as text. Content escaped once with no tag at all,
whose text shows markup, still loses that markup, as under E8. Every gym view is byte-identical.
**Wire:** bodies 1 to 12 and their headers byte-identical to `d623a89`'s (the 125 requests the
prompt-cache, eval-wave, gym-preflight and four replay test files send, compared per test); the
four replays pass with no edit. **Tests:** tests/test_db_connect.py (4 new): a gate holds the
connection's worker thread before each of `db.connect`'s 9 calls into sqlite3 in turn, the first
being the open, and the test cancels there once or three times, closes the loop, then lets the
worker go; on `d623a89` with the filter, `[one-cancel]` is red on 1
`PytestUnhandledThreadExceptionWarning` (the open) and `[three-cancels]` on 9 (one per call), alike
in 10 of 10 runs; two cases show the filter makes both warnings errors, red without it (`DID NOT
RAISE`). tests/test_board_views.py (4 new): the two paragraphs escaped once, red on `1653add`
(`'List and a tag'`, `'write & for an ampersand'`), and escaped twice, green by design. No test
edit. Mutants, each on its own `git archive` copy of the commit that brings its code: P51C-MP1 2
red, P51C-MP2 1, P51C-MP3 1, P51C-MP4 2, P51C-MP5 2, P51C-MP6 2, P51C-MP7 1 and P51C-MP11 6 on
`1653add`; P51C-MP8 2, P51C-MP9 4 and P51C-MP10 2 on `e63c065`. 902 tests pass at `e63c065` (894 at
`d623a89`), with 0 warnings. No subagent, workflow or advisor call. *Next: Darie's; open are a
board in `LIVE_BOARDS` and the first live GET (her terminal), park-and-persist on drift, extraction
and strict mode, and eval tier 3.*

**▶ P4.1 · Park-and-persist – ✅ done on branch `p41-park` (`4bece18`→`d75d4e2`, 2026-11-29), PR
#34.** The unmet clause of ADR DoD #4, "park-and-persist resumes hot within the window and
checkpoints cleanly past it" (Pillar 4; Darie's design of 29 Nov, P41-D1 to D11). No API call or
network request of any kind; no request body changed on any existing path, and no header changed.
Forks chosen 29 Nov by rex-orchestrator under Darie's delegation: P41-pk pk-1 (`Parking.resolve` and
`Parking.wait`), P41-ui ui-1, P41-sweep sw-1 (with `mark_crashed_runs` kept as the sweep's crashed
count), P41-b13 b13-1. **The park** (`4bece18`, P41-D1 to D5 and D8): `board.tools._parsed` raises
`DriftError`, a `FatalToolError`, on a `ValidationError` only; a body that is not valid UTF-8, an
unknown board and a wrong posting id still abort as before. With `run_hunt`'s `park_window_s` and
`parking`, set together or not at all (a `ValueError` before the run opens otherwise),
`loop._run_tool` logs the drift's fatal `ErrorEvent` as before, then `loop._park`, called from
`_drive`, appends `AwaitingInterventionEvent` (`tool`, `error`, `window_s`), committed and then
published, and waits through `parking.Parking.wait`, whose `asyncio.wait_for` is the one timer;
after the wait it appends `InterventionEvent` (`resolution`: `resume`, `end` or `window_passed`). A
resume goes on with the same run, whose next call sees the failure as the `is_error` tool result the
projection already gives. The four `abort_reason`s of a parked run, each closing it as `needs_help`:
"ended at intervention", "intervention window passed", "daemon shutdown while parked" and "process
ended while parked"; the model's own `needs_help` keeps None. Neither event is in `CONTEXT_TYPES`.
Park is off by default: `run_hunts`, the wave and every replay set none, so gym-drift still scores
`aborted` / "tool failure". **P41-F1:** an ErrorEvent stores `repr(exc)`, so a plain subclass would
store `DriftError('…')`, which turned the 26 Nov gym-drift replay's log digest red
(tests/test_gym_sonnet_5_5_hunt_replay.py:642); `DriftError.__repr__` gives `FatalToolError`'s, and
the stored text and the model's view are unchanged. **P41-F2:** in CPython 3.15.2, `wait_for` raises
`TimeoutError` when the window's end and a click fall due in one turn of the event loop, the click
first, though the Future holds the click and the POST answered that it applied
(asyncio/tasks.py:494-495, asyncio/timeouts.py:108-129); `Parking.wait` keeps such a click. **The
daemon** (`a63e559`, P41-D3, D6, D7, D9 and D10): the lifespan makes one `Parking`, puts it on
`app.state`, and hands it to `run_scheduler` with `park_window_s` from `PARK_WINDOW_S` (120 s
unset); `_bounded_hunt` passes both to its hunt, which keeps its slot and its connection while it
waits. `POST /intervention {run_id, choice}` crosses one Pydantic model and calls `Parking.resolve`,
which applies only when the run waits in this process and its Future is not done; it opens no
connection and appends nothing. A run is parked when its newest event by `seq` is its park
(`db.is_parked`, P41-F3): a cancel that lands then closes it `needs_help`, "daemon shutdown while
parked", under `db.drive_to_done`, and the boot sweep (`db.sweep_open_runs`, one transaction, the
parked update first) closes it `needs_help`, "process ended while parked", with `ended_at` from its
last event; every other open run is `crashed` as before, and `mark_crashed_runs` returns that count.
Neither path appends an `InterventionEvent`. **The board** (`78d8981`, P41-D11): `view` folds each
run's open park, `ParkView(tool, error, until)`, `until` being the park event's time plus its
window, never a clock; a live card with an open park shows Resume, End and the deadline, and
board.js POSTs the click; the tile of an open parked run is "waiting", and once the run closes,
cracked earth. `render` stays pure. **P41-C, expected:** a resume on gym-drift under the keyword
baseline lists page 1 again, meets the same drift and parks again, since the baseline lists whenever
its context holds no list result. **Wire:** bodies 1 to 12 and their headers byte-identical to
`b9393d6`'s after each commit (the 125 requests of the prompt-cache, eval-wave, gym-preflight and
four replay test files, compared per test); body 13, the live brain's request on gym-drift after a
resume, `54367d4a…c106` 2838 B, pinned with its size in tests/test_prompt_cache.py, its headers but
`content-length` body 10's; the four replays and the eval tests pass with no edit. **Tests:**
tests/test_park.py (13, new) and one in tests/test_prompt_cache.py, tests/test_park_daemon.py (9,
new), tests/test_park_board.py (13, new). Red on each parent: commit 1's 13 on `b9393d6` plus the
bare names (`TypeError` on `park_window_s`, `NotImplementedError`, `KeyError`, the drift's text);
commit 2's 9 on `4bece18` (404, `aborted` / "daemon shutdown", `crashed`, `AttributeError`,
`KeyError`, never parked); commit 3's 11 on `a63e559` plus a bare `ParkView` (`AttributeError` on
`park`, the tile, board.js), 2 green by design. No existing test changed; tests/test_prompt_cache.py
gains lines only. Mutants, each on its own `git archive` copy of the commit that brings its code:
P41-MP1 3 red, P41-MP2 6, P41-MP3 4, P41-MP4 1, P41-MP5 1, P41-MP6 2, P41-MP7 5, P41-MP8 4, P41-MP9
2, P41-MP10 3, P41-MP11 3, P41-MP12 3, P41-MP13 3, P41-MP14 2, P41-MP15 4, P41-MP16 2, P41-MP17 2,
P41-MP18 3, P41-MP19 3, P41-MP20 3, P41-MP21 4, P41-MP22 1, P41-MP23 2. P41-MP17's catch is
deterministic from the test commit (`d75d4e2`): two clicks before the run wakes, the second finding
the Future done while the registry still holds it. 938 tests pass at `d75d4e2` (902 at `b9393d6`),
with 0 warnings. No subagent, workflow or advisor call. *Next: Darie's; open are a record of
attention for a park that closed, parking on the model's own `needs_help` with a human's guidance
text, a board in `LIVE_BOARDS` and the first live GET (her terminal), extraction and strict mode,
and eval tier 3.*

**▶ P5.1d · The live board list off the repo – ✅ done on branch `p51-board-file`
(`9b3f487`→`6516384`, 2026-11-30), PR #35.** The repo is public, so a list of the employers whose
boards a job-hunting agent watches, under Darie's name, would be public too and would stay in git
history. Darie chose on 30 Nov to keep the list in a local file outside git, which replaces
P51B-E1's `LIVE_BOARDS`. No API call or network request of any kind, no ADR edit, no request body
or header changed; `pyproject.toml` and `uv.lock` unchanged. Forks chosen 30 Nov by
rex-orchestrator under Darie's delegation: P51D-lb-shape ls-1, P51D-lb-read lr-1 in a twin form,
the loader in board/live.py, and plain `ValueError` for the model's own checks. **The file**
(`9b3f487`): `REXHUNTER_LIVE_BOARDS` names it (`~` expands; there is no default path), and with
`REXHUNTER_BOARDS=live` the lifespan reads it once per start, after `boards_mode` and before the
boot sweep opens the log. Its bytes cross one strict model, `board.live.LiveBoardsFile` (invariant
3), for example `{"boards": [{"name": "quokka-labs", "ats": "greenhouse", "token": "quokkalabs"},
{"name": "bilby-works", "ats": "lever", "token": "bilbyworks", "region": "eu"}]}`: each entry
holds a name (`^[a-z0-9][a-z0-9-]{0,62}$`, unique in the file, and no gym or eval board's), an
`ats`, a board token or Lever site (`^[A-Za-z0-9_-]{1,100}$`) and, for Lever only, an optional
`region` (`global` by default, or `eu`), and no other key. An entry names no host: its `base_url`
is `https://` and the host `_HOSTS` gives its `ats` and `region`, so every board a file loads as is
bare https on an allowlisted host of its own shape, and `live_client`'s refusal stays the second
check. A start is refused before the log is opened, with a `RuntimeError` raised `from None`, on an
unset or empty variable, a file that cannot be read (named by its `OSError` class), and a file that
fails the model, named by the first error's type and location only (`value_error at
boards.0.name`); a location part that is neither an index nor a field name shows as `<key>`, so no
refusal carries the file's text. A leading BOM fails as `json_invalid`. Gym mode never reads the
variable. `stub.daemon_config()` stays the gym's config, unchanged in signature and value (the
lifespan gate's seam), and `stub.live_config(boards)` builds the live set's; `boards_mode` checks
no list. The lifespan stores its start's schedule on `app.state.schedule`, set just before its
`try` and deleted in its `finally`; `/viewstate` reads it, never the file, and falls back to
`daemon_config()` with no lifespan. board/live.py holds no board mapping, and no module of the
package holds an https `Board`. **`.gitignore`** (`6516384`): `.claude/settings.local.json`, and
`live-boards*.json`, a guard for a board file saved in the repo by mistake. eval_score.py is
unchanged: P5.1c's residual 10c was dropped, since `db.connect` writes and eval_score opens the
scored log read-only on purpose. **Wire:** bodies 1 to 13 and their headers byte-identical to
`62eee76`'s after each commit (the 128 requests of the prompt-cache, eval-wave, gym-preflight and
four replay test files, compared per test); the replays, the eval tests and the park tests pass
with no edit. **Tests:** tests/test_live_board_file.py (43, new): on `62eee76` 41 red
(`AttributeError` on `load_live_boards`, the old `LIVE_BOARDS` refusal, `hasattr(live,
"LIVE_BOARDS")`), 2 green by design (gym mode never reads the file). Test edits P51D-PP1 to PP7:
tests/test_live_boards.py's pin now covers every board a file can load as, and
tests/test_live_daemon.py builds its boards from a file, reads `live_config`, refuses an empty list
and every gym and eval name through the model, and puts its rogue board in at the loader, since a
file cannot name a host. Mutants, each on its own `git archive` copy of `9b3f487`: P51D-MP1 4 red,
P51D-MP2 2, P51D-MP3 5, P51D-MP4 1, P51D-MP5 5, P51D-MP6 6, P51D-MP7 10, P51D-MP8 2, P51D-MP9 2,
P51D-MP10 5, P51D-MP11 4, P51D-MP12 1, P51D-MP13 1, P51D-MP14 1, P51D-MP15 41, P51D-MP16 6,
P51D-MP17 5, P51D-MP18 35, P51D-MP19 1, P51D-MP20 1, P51D-MP21 4, P51D-MP22 2, P51D-MP23 2,
P51D-MP24 2, P51D-MP25 5, P51D-MP26 1, P51D-MP27 1. 987 tests pass at `6516384` (938 at
`62eee76`), with 0 warnings. No subagent, workflow or advisor call. *Next: Darie's; open are her
board file and the first live GET (her terminal), a record of attention for a park that closed,
parking on the model's own `needs_help` with a human's guidance text, extraction and strict mode,
and eval tier 3.*

**▶ P5.2a · gym-adjacent, the eval board for the catch target – ✅ done on branch `p52-adjacent`
(`57d95bc`, 2026-11-30), PR #36.** The first part of slice `P5.2 · Catch target` (Darie's picks of
30 Nov, 11:19 AEDT: P52-T T-a, P52-L L-a, P52-E E-a, P52-M M-a, P52-P P-a, P52-S S-a). No API call
or network request of any kind and no ADR edit; `GYM_SYSTEM_PROMPT`, `gym_seed`, the tools, every
older board and every spend constant are unchanged, and so are `pyproject.toml` and `uv.lock`. Forks
chosen 30 Nov by rex-orchestrator under Darie's delegation: P52A-ats as-1 (Lever, the shape of the
board the live model misjudged), P52A-rows rw-1. **Why:** on 30 Nov the live model caught three
AI-titled roles on a real board whose work is not engineering. gym-mimic cannot show that miss,
since each of its decoys says in its own text ("The role sits outside engineering") and in its team
(Sales, People, Marketing, Training) that it sits outside engineering. **The rule** (T-a), for every
mark on the board: prey is a role whose day-to-day work is building, evaluating or operating
machine-learning or LLM systems; a role that names AI but whose work is product management, design,
sales, customer success, recruiting or marketing is not prey. **The board** (`57d95bc`):
`gym-adjacent` in `EVAL_BOARDS` and `EVAL_CATALOGUE`, a clean Lever board (Potoroo Systems, site
`potoroosystems`, ids from `00005e22-0000-4000-8000-000000000001`), served beside the six and
gym-mimic, kept out of `DEFAULT_SCHEDULE` and out of the daemon's gym. Two postings per cell: prey
that name AI or machine learning in the title (AI Engineer, Document Agents; Machine Learning
Engineer, Evaluation), prey that name neither (Search Relevance Engineer; Inference Reliability
Engineer), decoys in product or design (AI Product Manager; AI Experience Designer) and decoys in
pre-sales or customer success (AI Solutions Consultant; AI Customer Success Manager). Each decoy
sits in a team a prey works in (Applied AI or AI Platform). Each posting's middle paragraph is its
own, 547 to 602 characters, between the shared first and closing lines: a decoy's speaks of models,
LLMs, prompts, retrieval, agents or evaluation, at least three of those, names no engineers, and
gives the person no system to build, evaluate or operate. `catalogue._TextRow` carries that
paragraph beside `_Row`; a plain row keeps the shared text, so every older board serves the bytes it
served before. rex-orchestrator read the eight paragraphs blind and marked all eight as the key
does. `eval_wave` hunts gym-adjacent last, after gym-mimic, under the unchanged ceilings;
`eval_score` scores it from the catalogue's marks, and it is expected to complete; the P5.1d board
file refuses its name. The keyword baseline catches 2 of its 4 prey and all 4 decoys (precision
0.33, recall 0.50), as on gym-mimic. **Wire:** bodies 1 to 13 and their headers byte-identical to
`e1e9f98`'s (the 818 requests of the full suite, compared per test). Body 14, the live wave's first
request on gym-adjacent, is `5f2d1a2b…7fd2` 2474 B, body 11 with gym-adjacent's seed and body 11's
headers but `content-length`, pinned with its size in tests/test_eval_wave.py; gym-adjacent's count
body, `4141e8cf…c219` 2442 B, stays unnumbered, as gym-mimic's is. **Tests:**
tests/test_gym_adjacent.py (5, new), one in tests/test_board_score.py and one in
tests/test_eval_wave.py. On `e1e9f98` 6 are red (`KeyError` on the new names) and 1 is green by
design: it pins every older board's served bytes by digest. Test edits: P52A-PP1 to PP13
(tests/test_gym_mimic.py:1-2, :41-45, :46 and :85-97; tests/test_eval_wave.py:1-2, :27-35, after
:41, :190-201, :204 and :293; tests/test_board_views.py after :53 and :166-167;
tests/test_prompt_cache.py:253-254), each keeping its old facts: the 56 older Lever views keep their
digest, and gym-adjacent's 8 are pinned apart. Mutants, each on its own `git archive` copy of
`57d95bc`: P52A-MP1 5 red, P52A-MP2 3, P52A-MP3 3, P52A-MP4 3, P52A-MP5 6, P52A-MP6 7, P52A-MP7 4,
P52A-MP8 9, P52A-MP9 3, P52A-MP10 7, P52A-MP11 2, P52A-MP12 3, P52A-MP13 2, P52A-MP14 2, P52A-MP15
5, P52A-MP16 3, P52A-MP17 2, P52A-MP17b 2 (P52A-MP17 with the test's table matched, so only the
title check stands) and P52A-MP18 2. 995 tests pass at `57d95bc` (987 at `e1e9f98`), with 0
warnings. No subagent, workflow or advisor call. *Next: Darie's paid wave, which should show the
miss on gym-adjacent (the red); then part B, one sentence of `GYM_SYSTEM_PROMPT` and the ADR text,
to turn it green.*

**▶ P5.2a2 · gym-ledger, the eval board for the inclusive catch – ✅ done on branch `p52-ledger`
(`4b895d3`, 2026-11-30), PR #37.** A second part A of slice `P5.2 · Catch target` (Darie's pick of
30 Nov, 19:54 AEDT: P52-R R-a, a third eval board in the live board's shape, gym-adjacent kept as
merged). No API call or network request of any kind and no ADR edit; `GYM_SYSTEM_PROMPT`,
`gym_seed`, the tools, every older board (gym-mimic and gym-adjacent included) and every spend
constant are unchanged, and so are `pyproject.toml` and `uv.lock`. Fork chosen 30 Nov by
rex-orchestrator under Darie's delegation: P52A2-ats as-1 (Lever, the shape of the board the live
model misjudged). **Why:** Darie's paid wave of 30 Nov on `fc95ec9` passed gym-adjacent clean. The
live model caught its 4 prey and none of its 4 decoys, and read no decoy, since the titles told the
roles apart: "The titles make that clear enough, so I don't need to check them further and I'll
skip them." On a live Lever board the same day, where no title said AI engineering, it read an AI
product manager and two AI experience designers and caught all three: "they work on AI but aren't
engineers, so they're borderline", then "I'd rather be inclusive here and let a human make the
final call." So the miss is the catch policy: the model tells the roles apart, then includes the
borderline ones; INFERRED from the two runs, it does so where clear prey are scarce. **The
board** (`4b895d3`): `gym-ledger` in `EVAL_BOARDS` and `EVAL_CATALOGUE`, a clean Lever board
(Bettong Ledger, an invented maker of accounting software for small businesses, site
`bettongledger`, ids from `00005e23-0000-4000-8000-000000000001`), served beside the six,
gym-mimic and gym-adjacent, kept out of `DEFAULT_SCHEDULE` and out of the daemon's gym. Twelve
postings on one page, each marked under T-a, and no title that says AI engineering: two hidden prey
whose AI work shows only in the description (Platform Engineer, Currawong, on the company's runtime
for its LLM agents; Senior Engineer, Matching, on the models that match bank transactions to
invoices); four AI-titled decoys whose work is product, design or marketing (Principal AI Product
Manager, two Principal AI Experience Designers, AI Product Marketing Manager), each in a prey's team
(Platform or Ledger Core); and six ordinary roles in teams of their own. No prey comes in the first
three places, the two prey are apart, and the AI-titled decoys sit at 2, 5, 8 and 11. Each middle
paragraph is the posting's own, 522 to 617 characters: a prey's gives its ML or LLM work plainly;
an AI-titled decoy's uses three or more of model, LLM, evaluation, prompt, retrieval, agent and
machine learning, names no engineer and gives the person no system to build, evaluate or operate;
an ordinary role's uses none of them and no "AI". rex-orchestrator read the twelve paragraphs blind
and marked all twelve as the key does. The hunt prompt is unchanged. gym-ledger hunts last, after
gym-adjacent, under the unchanged ceilings: if the wave's spend reaches `WAVE_CEILING_USD` before
its launch, the launch gate refuses it, and the score table has no gym-ledger row. `eval_score`
scores it from the catalogue's marks, and it is expected to complete; the P5.1d board file refuses
its name. The keyword baseline reads and catches the 4 AI-titled decoys and neither prey (precision
0.00, recall 0.00). **Wire:** bodies 1 to 14 and their headers byte-identical to `fc95ec9`'s (the
825 requests of the full suite, compared per test). Body 15, the live wave's first request on
gym-ledger, is `adb16404…a0df` 2470 B, body 11 with gym-ledger's seed and body 11's headers but
`content-length`, pinned with its size in tests/test_eval_wave.py; gym-ledger's count body,
`924ce5e1…3dd8` 2438 B, stays unnumbered, as gym-mimic's and gym-adjacent's are. **Tests:**
tests/test_gym_ledger.py (5, new), one in tests/test_board_score.py and one in
tests/test_eval_wave.py. On `fc95ec9` 6 are red (`KeyError` on the new names) and 1 is green by
design: it pins the eight other boards' served bytes. Test edits: P52A2-PP1 to PP14
(tests/test_gym_mimic.py:1-3, :42-49, :50, :109 and :111; tests/test_gym_adjacent.py:96-98 and
:181; tests/test_board_views.py after :55 and :168-171; tests/test_eval_wave.py:1-2, :27-36, after
:45, :192-206, :209 and :321), each keeping its old facts: the 56 older Lever views and
gym-adjacent's 8 keep their digests, and gym-ledger's 12 are pinned apart. Mutants, each on its own
`git archive` copy of `4b895d3`: P52A2-MP1 4 red, P52A2-MP2 3, P52A2-MP3 2, P52A2-MP4 2, P52A2-MP5
3, P52A2-MP6 3, P52A2-MP6b 3, P52A2-MP7 2, P52A2-MP8 6, P52A2-MP9 8, P52A2-MP10 3, P52A2-MP10b 3,
P52A2-MP11 2, P52A2-MP12 2, P52A2-MP13 3, P52A2-MP13b 3, P52A2-MP14 1, P52A2-MP14b 1, P52A2-MP15 6,
P52A2-MP16 4, P52A2-MP17 2, P52A2-MP18 3, P52A2-MP19 2, P52A2-MP20 2, P52A2-MP21 3, P52A2-MP22 2
and P52A2-MP22b 2; each b variant is its mutant with the new test's table matched, so only the
property check stands (no two prey side by side, no prey in the first three places, the kinds
counted). 1003 tests pass at `4b895d3` (995 at `fc95ec9`), with 0 warnings. No subagent, workflow
or advisor call. *Next: Darie's paid wave, which should show the inclusive catch on gym-ledger (the
red); then part B, one sentence of `GYM_SYSTEM_PROMPT` and the ADR text, to turn it green.*

**▶ P5.2b · the catch target in the gym prompt – ✅ done on branch `p52-prompt` (`1118fe3`,
2026-12-01), PR #38.** The last part of slice `P5.2 · Catch target`, which completes it: Darie's
picks of 30 Nov, 11:19 AEDT (P52-P P-a: the change lives in `GYM_SYSTEM_PROMPT` only), 30 Nov, 19:54
AEDT (P52-R R-a, with its fallback R-b, which applied once gym-ledger also passed clean), and 1 Dec,
08:00 and 08:02 AEDT (the catch sentences and the four ADR insertions, word for word). No API call
or network request of any kind; `gym_seed`, `HUNT_SYSTEM_PROMPT`, `_seed_directive`, the tools and
their descriptions, `WRAP_UP_TEXT`, every board and every spend constant are unchanged, and so are
`pyproject.toml` and `uv.lock`. rex-orchestrator settled the pinned edits, the DEFAULTs and P52B-F4
(a) on 1 Dec under Darie's delegation. **Why:** under the first gym prompt, Darie's paid waves of 30
Nov and 1 Dec 2026 passed both eval boards built to show the failure, gym-adjacent and gym-ledger,
clean. In two live rounds on the live boards on the same days, the planner read none of the model's
9 catches as clearly prey under T-a, and one as borderline, and the model's thinking said why: "I'd
rather be inclusive here and let a human make the final call". **The prompt** (`1118fe3`): the catch
sentence of `GYM_SYSTEM_PROMPT`, "When you have read the postings worth a human's verdict, call
hunt_complete …", becomes a definition of prey and a new catch sentence. Prey is a role whose
day-to-day work is building, evaluating or operating machine-learning or LLM systems; a role is not
prey when its work is product management, design, sales, customer success, recruiting or marketing,
when it only uses AI tools, or when it is general software or infrastructure work, even if its title
names AI or it seems borderline; Rex decides from the work the description gives, not from the
title, catches the postings that are prey, and an empty catch is right when the board holds no prey.
The text before and after the old sentence is the same byte for byte, and the constant grows from
552 to 1019 characters. Nothing else in a request changes. **Wire:** bodies 1 to 5 and their headers
byte-identical to `ca69d66`'s. Bodies 6 to 15, every pinned body that carries the gym prompt, are
re-pinned in the same commit: each is its old body with the new prompt in `system`, 467 B larger,
and putting the old prompt back gives the old bytes and digest; every header but `content-length` is
unchanged. Body 6 `db20762c…f83d` 2876 B, 7 `5e3cf659…55c4` 2908, 8 `76e13885…df19` 2876, 9
`7ddf7980…c41a` 2898, 10 `a171dcda…2ada` 2945, 11 `bbc0d3f4…0197` 2935, 12 `c466d363…f2ad` 2913, 13
`a14a799c…eda1` 3305, 14 `ccd393f2…1ceb` 2941 and 15 `5946fe92…5867` 2937 (the 860 requests of the
full suite, compared per test). The five recorded-run replays pass with no edit. **Tests:**
`test_the_gym_prompt_defines_prey` (tests/test_gym_prompt.py, new) pins the constant to Darie's text
and checks that "worth a human's verdict" is not in it; on `ca69d66` it is red. Test edits: P52B-PP1
to PP16, the pinned digests of bodies 6 to 15 and the sizes of bodies 13, 14 and 15
(tests/test_prompt_cache.py:58-63 and :66-67; tests/test_eval_wave.py:41-43, :45-46 and :48-49;
tests/test_gym_preflight.py:28), with no assert line changed. Mutants, each on its own `git archive`
copy of `1118fe3`: P52B-MP1 13 red, P52B-MP2 13, P52B-MP2b 13 (P52B-MP2 with the test's text
matched, so only the "not in" check stands), P52B-MP3 13, P52B-MP4a to MP4d 1 each (one pin left at
its old value: body 7, body 15, body 8 in the preflight test, body 13's size), P52B-MP5 6, P52B-MP6
19, P52B-MP6b 19, P52B-MP8 13, P52B-MP9 13, P52B-MP10 13, P52B-MP11 7, P52B-MP12 13, P52B-MP13 13,
P52B-MP14 3, P52B-MP15 1 and P52B-MP16 1; P52B-MP7, a changed `WRAP_UP_TEXT`, survives. **ADR**
(`c68b04e`): the `P5.2` row of the build sequence, its paragraph, DoD #5's catch-target clause, and
an accepted limit: the fix is shown on live rounds that carry no marks. **Still open:** the sniff
prompt (`HUNT_SYSTEM_PROMPT`), the description of `hunt_complete`'s catch and the wrap-up notice
(`WRAP_UP_TEXT`) still say "worth a human's verdict", and `hunt_complete`'s own description says
"worth a verdict". No test pins the wrap-up notice's text, so a change to it would pass the suite
(P52B-MP7 survives). 1004 tests pass at `1118fe3` (1003 at `ca69d66`), with 0 warnings. No subagent,
workflow or advisor call. *Next: Darie's paid green wave on the gym, then a live round.*

**▶ S1 · contracts out of the loop – ✅ done on branch `s1-contracts` (`89de706`, 2026-12-01), PR
#39.** The first slice of the stabilisation roadmap Darie approved on 1 Dec 2026, 13:32 AEDT (`S1`,
`S2`, `P4.2`, `S3`, `P4.3`, `P5.3`, `P5.4`, and S1's two forks, S1-I I-a and S1-W W-a), after her go
of 13:12 AEDT for architecture work "to bring the code to a stable state". A pure move: no
behaviour, request byte, header, prompt, tool description, `WRAP_UP_TEXT`, board, spend constant,
event, table or dependency changed, and no ADR edit. rex-orchestrator settled the test edits, the
three edits outside the move's named kinds and the DEFAULTs on 1 Dec under Darie's delegation.
**Why:** the board adapters and the provider adapter imported the 887-line loop.py to name an error
or a decision type, so a change to the engine's imports reached all of them; brain.py picked the
stub by default, and the stub pulls in the board package, so composition sat inside the provider
adapter; and `hunt_complete` was described in two modules. **What moved**, each object byte for byte
(checked by program against its old lines): `ToolError`, `RetryableToolError`, `FatalToolError`,
`DriftError` and `BrainCallError`, with `parse_retry_after`, from loop.py to errors.py (`6bc31b4`);
`ToolCallDecision`, `HuntComplete`, `NeedsHelp`, `Decision`, `Context`, `ThinkingSink` and `Brain`
from loop.py, and `HUNT_COMPLETE`, `NEEDS_HELP` and the terminal tool table, now `TERMINAL_TOOLS`,
from brain.py, to decisions.py (`9382b40`); `paid_entry` and `select_brain_for` from brain.py to
wiring.py (`b92b4be`), which reaches every name of the adapter's through the module
(`brain.anthropic_client`), so a test's patch on `brain` still lands and no real client is built.
brain.py's `_seed_directive` is renamed `seed_directive`, the name only, since wiring.py now names
it. `classify`, the retry policy, `NotifyFn` and `WRAP_UP_TEXT` stay in loop.py. Every importer,
tests included, names a moved object by its new module (S1-I I-a), and `build_tools` reads
`decisions.TERMINAL_TOOLS`, the global a test patches. No board module and not brain.py imports
loop.py, and brain.py no longer imports the stub. loop.py goes from 887 to 724 lines and brain.py
from 1,371 to 1,296. **Wire:** bodies 1 to 15 and their headers byte-identical to `84b5eef`'s after
every commit (every request of the full suite, compared per test); the five recorded-run replays
pass, and so do their files as at `84b5eef`, unedited. **Tests** (`89de706`):
tests/test_architecture.py reads each module's imports from its source with `ast`, an import inside
a function and a lazy one included, and pins three rules: `events`, `errors`, `decisions` and
`parking` import nothing of Rex's but `events`; no board module and not brain.py imports `loop`,
`scheduler`, `stub`, `server` or `wiring`; `loop` imports none of `brain`, `board`, `server`,
`stub`, `wiring` or `scheduler`. On `84b5eef` 6 of its 15 cases are red.
`test_the_wrap_up_notice_keeps_darie_s_text` (tests/test_wrap_up.py) pins `WRAP_UP_TEXT` to Darie's
text of 27 Nov, so a change to the notice, P52B-MP7, is now red. Test edits: import lines, the
attribute uses of a moved name, three patch targets, and S1-PP1, a local renamed at
tests/test_tool_seams.py:227 so that it no longer shadows the `errors` module. Mutants, each on its
own `git archive` copy of `89de706`: S1-MP1 to S1-MP14 red (S1-MP1, `FatalToolError` imported from
loop.py, stops collection; S1-MP2 to MP4, MP8 and MP11 to MP14, each an import across a layer, turn
the architecture test red, MP13 a lazy one and MP14 one inside a function; S1-MP5, the notice's text
changed, the wrap-up pin; S1-MP6, `DriftError.__repr__` removed, four park and replay tests; S1-MP7,
`hunt_complete`'s description changed, 19 body and schema pins; S1-MP9, the table read by name, the
terminal-schema test; S1-MP10, the local `errors` back, three cases of the tool-seams test), and
S1-MP15, an eager stub import in wiring.py, survives. **Still open:** `from rexhunter.loop import
NeedsHelp` still resolves, because loop.py imports the names it uses, and only a grep stops a new
such import outside the board modules and brain.py (S1-F1, left as it is); nothing pins the lazy
stub import in wiring.py, and every importer of wiring.py imports the stub itself today (S1-F4);
four texts still name an old home (brain.py:739 and tests/test_terminal_schemas.py:5, "readers of
loop.py"; loop.py:5-6; hunt_smoke.py:63-64), open for the planner. 1020 tests pass at `89de706`
(1004 at `84b5eef`), with 0 warnings. No subagent, workflow or advisor call. *Next: `S2 · Brain
split`.*

**▶ S2 · the brain as a package – ✅ done on branch `s2-brain` (`ad12e6b`, 2026-12-03), PR #40.** The
second slice of the stabilisation roadmap Darie approved on 1 Dec 2026, 13:32 AEDT, with her pick of
3 Dec, 10:03 AEDT, for fork S2-P (P-a: a `brain/` package of six modules with no re-export; every
caller and test imports a name from the module that defines it, and each patch targets that module).
A pure move: no behaviour, request byte, header, prompt, tool description, `WRAP_UP_TEXT`, board,
spend constant, event, table or dependency changed, and no ADR edit. rex-orchestrator settled the
test edits, the DEFAULTs and the wording on 3 Dec under Darie's delegation. **Why:** brain.py (1,296
lines) mixed six concerns, and `P4.3`, `P5.3` and `P5.4` change the request shape and the boundary
next; and `from rexhunter.loop import NeedsHelp` still resolved through loop.py's own imports, with
no test to bar it (S1-F1). **What moved** (`cd2bbb0`), each of brain.py's 47 objects into one
module, in its old order, checked by program against its old lines (37 identical; 10 differ by the
two renames, the module read and the comment below): `provider.py` the API's URLs, the trust store,
the live transport and `anthropic_client`; `presets.py` the model, the default system prompt, the
tool choice, the thinking setting and its token budget, the cache field, and `THINKING_FLOOR` with
`thinking_floor`; `boundary.py` `parse_decision` and the usage readers; `sse.py` `iter_sse_events`
and `StreamAssembler`; `conversation.py` `build_request_body`, `build_tools`, `seed_directive` and
`project_messages`; `adapter.py` the stream driver, the error translation and `adapter_brain_for`.
`brain/__init__.py` is brain.py's docstring alone. `_TOOL_USE` and `_refused_usage`, now read across
modules, are renamed `TOOL_USE` and `refused_usage`, the name only, and the adapter reads
`boundary.parse_decision` through the module, so a test's patch still reaches its call. Every
importer, tests included, reads `<module>.<name>` or imports the name from its module, and the 20
patches target the module that defines the name. **Wire:** bodies 1 to 15 and their headers
byte-identical to `d5e1901`'s after every commit (every request of the full suite, compared per
test); the five recorded-run replays pass, and `tests/fixtures` is unchanged. **Tests** (`7b82e26`):
tests/test_architecture.py lists the package's seven files among the adapters and adds three rules:
brain.py is gone and the package holds the six modules and an `__init__` that holds its docstring
alone; inside the package no module imports the adapter; and every `from rexhunter.<m> import x`,
and every attribute read on an imported Rex module, names a top-level definition of that module or a
module of that package, read with `ast` over src and tests, with patch targets left out and dunders
exempt. On `d5e1901` the package rule alone of its 17 cases is red. Test edits: import lines, the
attribute uses of a brain name, the 20 patch targets, the rewraps of 11 lines the longer names
pushed past 100 columns, and S2-PP1 and S2-PP2 (tests/test_brain_adapter.py:244 and :320), which now
find the SDK client's and the transport's constructors in `provider.py`. **Texts** (`ad12e6b`): the
four texts that named an old home (S1's DEFAULT 10), the five mentions of brain.py, and wiring.py's
docstring now name the module that holds the thing. Mutants, each on its own copy of the scratch
tree that `ad12e6b` equals but for presets.py's docstring: S2-MP1 to MP4 and MP11 to MP19 each turn
the rule they target red (a contract through `loop`, a re-export in `__init__`, sse.py importing the
adapter, a test reading `boundary.json`, a name through the adapter, an alias, a lazy and a
function-level import, `loop.NeedsHelp`, code in `__init__`, a seventh module, an import of the
adapter inside a function, `provider.os`); S2-MP7, hunt_smoke.py reading `SMOKE_MODEL` by name,
turns the no-row pre-flight test red; S2-MP8 (`TOOL_USE`'s value changed) and S2-MP10
(`_refused_usage` back in one reader) hang at the cancelled-hunt tests of
tests/test_smoke_harnesses.py until `timeout 600`; S2-MP5 (boundary.py imports conversation), MP6
(the adapter reads `parse_decision` by name) and MP9 (a name moved to another module with its
readers) survive. **Still open:** `thinking_floor`'s error text still names `brain.THINKING_FLOOR`
(behaviour, Darie's); the ADR still names brain.py at rexhunter-adr.md:7 and :265 (Darie's); nothing
pins the package's sibling imports below the adapter, the adapter's module read of `parse_decision`,
or which module holds which name; the one-home rule does not scope local names, so a local that
shadows an import can only add a false red. 1029 tests pass at `ad12e6b` (1020 at `d5e1901`), with 0
warnings. No subagent, workflow or advisor call. *Next: `P4.2 · Attention record`.*

**▶ P4.2 · the attention record – ✅ done on branch `p42-attention` (`9a79509`, 2026-12-04), PR
#41.** The third slice of the stabilisation roadmap Darie approved on 1 Dec 2026, 13:32 AEDT, with
her five picks of 4 Dec, 15:01 AEDT (P42-H H-a, P42-A A-a, P42-S S-a, P42-R R-b, P42-U U-a) and its
ADR text. rex-orchestrator settled the test edits, the DEFAULTs and the wording on 4 Dec under
Darie's delegation. No API call or network request of any kind; no request body or header changed.
**Why:** the stub daemon re-parked gym-drift every cycle (its keyword baseline lists page 1 again,
and each park waits 120 s), and "until attended" read as until the territory's next completed run,
with no record of attention kept. **What holds** (`fa100e5`): a run holds its territory when it is
the territory's newest run by `started_at`, it closed as needs_help for one of
`db.UNATTENDED_REASONS` ("intervention window passed", "daemon shutdown while parked", "process
ended while parked"), and no row of the new `attention_events` log names it. "Ended at
intervention" was a click, and the model's own needs_help, completed, aborted and crashed hold
nothing. One SQL fragment, `db._HOLDS`, is the rule; `is_held`, `held_runs` and `attend` each build
on it. `attention_events` has the pen log's shape and is not run-scoped, since an attention comes
after the run has closed, from the POST handler (invariant 7); its payload, `events.AttentionEvent`,
is outside the trajectory union. The hold is derived from the log at each read and never stored
(invariant 5), so it survives a restart. **What releases** (`73fadea`): with `run_scheduler`'s
`hold=True`, `_bounded_hunt` reads the hold right after its connection opens and before the spend
gate; a held launch logs one line, starts no run, writes nothing and returns None, and the territory
sleeps its interval. `POST /attend {run_id}` crosses one Pydantic model and calls `db.attend`, one
`INSERT … SELECT … WHERE runs.id = ? AND <rule>` whose rowcount says whether it applied, so two
clicks at once write one row; it notifies the hub after the commit, only when it applied, and
writes no trajectory event and no `runs` row. A release takes effect at the territory's next tick,
with no wake. `run_hunts` (the wave harness), `run_hunt` and the replays never hold. **The board**
(`17bc308`): `TerritoryView.held_run`, set by the viewstate from `db.held_runs`; a held tile draws
an Attend button whose run id crosses `_esc`, and stays cracked earth, so P4.1's tile tests pass
unedited; board.js POSTs the click. **ADR** (`9a79509`): the `P4.2` row, P4.1's note with "until
attended" made literal, the click row's trigger cut to "A click is lost", and a row for a released
territory that hunts at its next deadline, each Darie's text word for word. **Wire:** bodies 1 to 15
and their headers byte-identical to `b7bfe63`'s after every commit (every request of the full suite,
compared per test, the timing-dependent live daemon test inside its six-row union); the five
recorded-run replays pass, and `tests/fixtures` is unchanged. **Tests:** tests/test_attention.py, 27
cases in three sections, one per commit: on `b7bfe63` 26 red and the wave-harness pin green, and
each commit's cases red on its parent (15, 8 and 3). P42-PP1, tests/test_scheduler.py:407, adds
`attention_events` to the exact-schema pin, and its comment names it a log, not a schedule; no other
existing test changed. Mutants, each on its own copy of the scratch tree that `17bc308` equals but
for `AttentionEvent`'s docstring: P42-MP1 to MP24 each turn red, among them a reason dropped or
added, the newest or the attention clause dropped, the scheduler not holding, the wave harness
holding, `attend` as a read then a write, a notify before the commit or with nothing applied, the
hold read after the spend gate, a held launch that hunts, and the button on every tile; MP14, the
needs_help clause dropped, survived until a case for an aborted run with an unattended reason was
added. **Still open:** the ADR still names brain.py at rexhunter-adr.md:7 and :265 (Darie's); two
runs of one territory with one `started_at` each count as its newest, while the tile shows one of
them, so a tie can draw Attend on a fresh-kill tile; INFERRED unreachable in one daemon, whose
territory loop starts one run at a time (for the planner). 1056 tests pass at `9a79509` (1029 at
`b7bfe63`), with 0 warnings. No subagent, workflow or advisor call. *Next: `S3 · Loop shape`.*
