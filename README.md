# RexHunter 🦕

**A tiny-armed T-Rex that hunts AI-engineering jobs while you sleep – and brings them back for you to judge.**

Local-first, single-user autonomous job-hunting agent on a "terrarium" model: a background
daemon hunts roles on a schedule, survives the hazards of a mock job-board gym, and drops
promising postings into a pen for a human verdict. State is event-sourced – a monotonic SQLite
log is the single source of truth – and the frontend is a retro-game projection of that log:
the agent's actual trajectory replayed as a creature moving through its world.

> **Status: build-in-public.** Persistence (`P1`), the typed event model + validation
> boundary (`P2.1`), the hand-rolled agent loop + `@rex_tool` harness (`P2.2`), the concurrent
> hunt scheduler (`P2.3`), durable pause & HITL – the prey pen + Feast/Release/Amber verdict
> machine (`P4`) – and the streaming hub (`P3`) are done and gate-tested. The gym board (`P2.4`)
> is done too: a mock job board in Greenhouse and Lever shapes with injected hazards, which the
> daemon hunts in-process, by default with a no-spend keyword baseline. Eval tier 2 (`P2.5`) is
> done: a score folded from a hunt's own log against the gym's planted marks, a mimic board whose
> decoys look like prey by title, and a one-wave harness. The brain socket (`P5`) is
> done through its streaming `ThinkingDelta` relay and live daemon wiring (W.1–W.3): the real
> streaming/thinking `brain()` now runs in the daemon (opt-in via `REXHUNTER_BRAIN=live`; the
> no-spend stub still drives by default), with extraction/strict mode and the live ATS
> (Greenhouse/Lever) adapter the remaining P5 runway. The projection spine – reducer, assembler,
> and retro-game renderer (`view`/`viewstate`/`render`, property-tested) – has shipped, and the
> game-state layer on top of it is done and browser-verified: run/territory overlays with recorded
> budget ceilings, live run-finished pulses, per-territory scene tiles
> (fresh-kill/cracked-earth/hunting/dormant), and depleting HP/stamina bars. The aesthetic skin
> (pixel/CRT, sprite keyframes, day/night scene) has shipped too. Slice IDs, order, and gates live
> in the [ADR](rexhunter-adr.md#build-sequence-canonical).

## Core constraints

Four of seven invariants; the rest are in the [ADR](rexhunter-adr.md).

- **Write-ahead log.** Every event commits to SQLite *before* anyone sees it. The log is truth;
  the live stream is only a notification – a missed message is replayed from the log. Durability
  lands before the LLM: a crash at step 9 of a 10-step hunt must never re-pay for steps 1–8.
- **Projection, never authority.** Everything the UI shows is derived from the log. The live
  view and the ghost replay of a finished hunt are the same renderer reading the same events at
  different cursors.
- **Validate at the boundary.** Raw bytes (scraped HTML, HTTP responses, LLM output) cross
  exactly one Pydantic validation line on entry; only typed objects exist inside. LLM output is
  untrusted input.
- **Tiny Arms.** Rex structurally cannot apply, send, or submit – no such tool is registered.
  A human "Feast" verdict is a database state transition, not a confirmation dialog.

## Architecture at a glance

One data path, end to end. A hunt writes events; everything else is a reader.

```
   hunt task                                         browser
  (agent loop)                                    (retro-game UI)
      |                                                 ^
      | 1. append event                                 | 4. SSE stream
      v                                                 |    (Last-Event-ID resume)
  +-----------+   2. after commit   +---------------+   |
  | SQLite    | ------------------> | broadcast hub | --+
  | WAL log   |   3. notify         | (per-viewer   |
  | (truth)   |                     |  async queues)|
  +-----------+                     +---------------+
      ^
      | many readers, one writer (WAL); a ghost replay
      | reads the same log at a different cursor
```

Downstream is a firehose (SSE, `Last-Event-ID` resume); upstream is the occasional verdict
(plain HTTP POST). The hub may drop messages – correctness lives in the log, not the stream.

## Tech stack

- **Python 3.15 / asyncio** – one process, one event loop, no external services.
- **FastAPI + uvicorn** – lifespan launches the background daemon; SSE + POST endpoints.
- **SQLite + aiosqlite, WAL mode** – the trajectory store: one file, one writer, many readers.
- **Pydantic v2** – events are a discriminated union, validated at the network edge.
- **Hand-rolled agent loop – no LangChain, no LangGraph.** The ~150-line loop, the tool
  contract, and the trajectory store *are* the point of this project; a framework would hide
  exactly the control flow and durable-state machinery it exists to build.
- **Tooling:** `ruff`, `pyright` (strict), `pytest` – configured in `pyproject.toml`, pinned in
  `uv.lock`.

## Build status

Status projection of the [ADR build sequence](rexhunter-adr.md#build-sequence-canonical) – the
ADR owns the order and gates; this table tracks only status. Slices are named by **slice-ID**
(`P<n>`, pillar-keyed), never a build-order number.

| Slice | What | Pillar | Status |
|---|---|---|---|
| Baseline | Prototype daemon – FastAPI lifespan + loop + SSE + in-memory list | – | **Done** |
| `P1` | **Persistence** – in-memory list → SQLite WAL event log (`runs`, `trajectory_events`) | 1 | **Done** |
| `P2.1` | **Typed events** – discriminated-union model + validation boundary (`events.py`) | 2 | **Done** |
| `P2.2` | **Loop & tool harness** – `@rex_tool` registry, validate → execute → append, error taxonomy | 2 | **Done** |
| `P2.3` | Hunt scheduler – bounded concurrent-hunt task group + per-territory deadlines, wired into the daemon lifespan | 2 | **Done** |
| `P2.4` | Gym board – a mock board in Greenhouse and Lever shapes with injected hazards, the `list_postings` and `read_posting` tools, and catch by reference; the daemon hunts its six boards | 2 | **Done** |
| `P2.5` | Gym eval, tier 2 – a mimic board whose decoys look like prey by title, a score folded from a run's log against the gym's planted marks, and a one-wave harness (`eval_wave`, `eval_score`) | 2 | **Done** |
| `P4` | Durable pause & HITL – prey pen + Feast / Release / Amber verdict machine (`verdicts.py`) | 4 | **Done** |
| `P5` | Brain socket – provider-agnostic LLM, native tool calling, thinking-token relay | 5 | **In progress** – Units 1–2c (brain-in-loop, first paid calls), Unit 3 (streaming `ThinkingDelta` relay + signed-block replay, one gated thinking-on live hunt), and daemon live-wiring (W.1–W.3, streaming/thinking brain in the real lifespan) done; extraction/strict mode remains; the live Greenhouse and Lever adapters landed in `P5.1` |
| `P5·W.1–W.3` | Daemon live-wiring – brain selection + id-scoped daemon spend ceiling; streaming/thinking brain wired into the lifespan | 5 | **Done** – streaming/thinking brain runs in the real lifespan |
| `P5.1` | Live boards – the spend guards (prompt caching on the live brain with its cache tokens priced, the daemon's spend ceiling over a rolling 24 h, a wrap-up notice before a run's last call), then the Greenhouse and Lever adapters on live boards behind a host allowlist, hunted once a day, each territory's next hunt derived from the log | 5 | **Done** – Part A (PRs #28 to #30), Part B (PRs #31 and #32) and P5.1d; live mode reads its boards from a local JSON file named by `REXHUNTER_LIVE_BOARDS` and kept out of the repo, and without a valid file `REXHUNTER_BOARDS=live` refuses to start |
| `P4.1` | Park-and-persist – a hunt that meets schema drift records that it waits, then waits in memory up to `PARK_WINDOW_S` (120 s by default) for a human's Resume or End on its run card; Resume wakes the same run, and End, the window passing, a shutdown or a crash closes it at that checkpoint as `needs_help` | 4 | **Done** – PR #34; park is on in the daemon only |
| `P3` | Streaming hub – per-viewer broadcast queues, snapshot + catch-up + `Last-Event-ID` resume | 3 | **Done** – prototype poll retired; `/events` streams from the real in-process hub |
| Frontend spine | view/viewstate/render – pure projection reducer + assembler + renderer, property-locked | – | **Done** |
| Frontend game state | runs ⊕ overlay + recorded budget ceilings + run-finished pulse + territory tiles (incl. dormant/cracked-earth) + HP/stamina bars + sprite-state hooks | – | **Done** – browser-verified; ADR Pillar 5 §6 (budget guards as HP/stamina mechanics) closed |
| Aesthetic skin | Retro dino-game visual skin: pixel/CRT CSS, sprite keyframes on the data-rex hooks, day/night scene, damage/feast cues | – | **Done** |

Gates are test-first and defined in the ADR. `P1`'s gate (`tests/test_stage1_gate.py`): a real
hunt subprocess is `kill -9`ed mid-append; every confirmed event must survive the restart and the
dangling run must be marked `'crashed'` at boot. `P2.2`'s gate (`tests/test_stage2_gate.py`): a
tool that raises, one that hangs past its timeout, and a stub brain naming an unknown tool each
produce typed events and a clean run outcome — never an unhandled exception escaping the loop.
`P2.3`'s gate (`tests/test_invariant7.py` + `tests/test_scheduler.py`): the same three failures
hold under a bounded group of N concurrent hunts, each its own writer, with the per-run `seq`
cursor proven collision-free and gapless by a one-clause `WHERE run_id = ?` mutant. `P4`'s gate
(`tests/test_stage4_gate.py`): boot the daemon through the real lifespan, pen a posting, drain,
and boot again over the same file — the prey survives the restart, verdicts still apply, a
double-FEAST and a replay-across-restart are no-ops (one event, one job ever), and the boot
crash-sweep marks a dangling run `'crashed'` while leaving the committed prey untouched.

## Getting started

Requires [uv](https://docs.astral.sh/uv/) – it manages the Python 3.15 toolchain and the virtualenv.

```bash
git clone https://github.com/dariero/RexHunter.git
cd RexHunter
uv sync                            # creates .venv, installs runtime + dev tools from uv.lock

uv run uvicorn --app-dir src rexhunter.server:app --reload   # daemon → http://127.0.0.1:8000

# quality gates
uv run ruff check . && uv run ruff format --check .
uv run pyright
uv run pytest                      # incl. P1's kill -9 crash-durability gate
```

## Full architecture

[`rexhunter-adr.md`](rexhunter-adr.md) – the complete design record: five pillars, seven
invariants, and the rejection record for every alternative considered (Postgres, Kafka,
LangGraph, Temporal, and more).
