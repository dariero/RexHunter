# RexHunter🦖 – System Design Map & Architectural Decision Record

**Status:** Accepted · **Date:** 2026-06-11 · **Owner:** Darie
**Scope:** Local-first autonomous job-hunting agent ('terrarium' model) – background daemon, event-sourced state, retro-game frontend projection, human-in-the-loop verdicts.
**Build philosophy:** Hand-rolled primitives over frameworks where the primitive *is* the learning objective. Boring technology everywhere else. Every dependency must replace more than ~100 lines we would otherwise understand.

> **Logged exception (W2.0): the Anthropic SDK.** `anthropic` is the brain adapter's HTTP client although it does **not** meet the ~100-line rule: in raw mode it takes over only the endpoint, the auth headers and the status-to-exception mapping – about 10 lines of `brain.py` – while the SSE assembler and `parse_decision` stay hand-rolled (Pillar 5). The reason is W2.0 decision of record **D1** (Darie, 9 Nov 2026: the brain adapter uses the Anthropic SDK – not the Unit 2a tool-schema "D1"), not this rule. The rule stands, unchanged, for every other dependency.

---

## Decision summary

| # | Decision | Chosen | Rejected |
|---|----------|--------|----------|
| 1 | Persistence & trajectory store | SQLite (WAL) monotonic event log | PostgreSQL, Kafka/Redis Streams, vector DBs, JSONL files |
| 2 | Agent loop & tool harness | Hand-rolled async loop + decorator-derived tool registry | LangChain, LangGraph, CrewAI, PydanticAI |
| 3 | Real-time UI transport | SSE over write-ahead log + in-process broadcast hub | WebSockets, long-polling, short polling |
| 4 | Human-in-the-loop pause | Durable table state (`awaiting_verdict`) + park-and-persist hybrid | RAM-held `asyncio.Future`, Temporal, Celery |
| 5 | LLM integration | Native tool calling + constrained decoding, Pydantic validation at the network edge | Prompt-begging for JSON, regex extraction, framework output parsers |

## System invariants (cross-cutting laws)

These bind every pillar. A change that violates one of these is an architecture change, not a refactor, and requires updating this ADR.

1. **Write-ahead rule.** Every event is committed to the SQLite log *before* it is published to the broadcast hub. The log is truth; the stream is notification. Any consumer that misses a publish recovers from the log.
2. **Projection law.** All state shown anywhere (UI sprites, HP bars, territory status, prey pen) is derived from the event log or from tables transactionally maintained alongside it. Nothing in the frontend is authoritative. The live renderer and the ghost-run replayer are the same renderer fed by different cursors.
3. **Validate at the boundary, typed everywhere inside.** Raw bytes (HTTP responses, LLM output, scraped HTML) cross exactly one Pydantic validation boundary on entry. From that line inward, only typed objects exist. LLM output is untrusted input and is treated with the same suspicion as scraped HTML.
4. **Tiny Arms consent law.** RexHunter cannot perform any externally visible side effect (submitting, sending, applying) – structurally, not by convention. There is no tool registered that can do it. Human approval is a database state transition, not a UI confirmation dialog.
5. **Derive, don't store.** Aggregate state (HP, run statistics, day/night phase) is computed by folding over events or from the clock, never stored as a second mutable copy that can drift from the log.
6. **Raw I/O snapshots.** Every tool event payload carries the raw request and raw response bytes it operated on. Consequences: ghost replays need no network, and every dead run is automatically a pytest regression fixture.
7. **Single writer per run.** Only the hunt task that owns a run appends to that run's events. Readers are unlimited (WAL mode guarantees this is safe).

---

## Pillar 1 – The Monotonic Event Log & Persistence

### The Architecture (The What)

Two tables form the entire persistence core:

```sql
CREATE TABLE runs (
    id           TEXT PRIMARY KEY,            -- uuid4
    territory    TEXT NOT NULL,
    started_at   TEXT NOT NULL,               -- ISO 8601 UTC
    ended_at     TEXT,
    outcome      TEXT,                        -- 'completed' | 'aborted' | 'crashed' | NULL while live
    abort_reason TEXT
);

CREATE TABLE trajectory_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,  -- global monotonic stream cursor
    run_id     TEXT NOT NULL REFERENCES runs(id),
    seq        INTEGER NOT NULL,                   -- per-run replay cursor
    type       TEXT NOT NULL,                      -- discriminator of the Pydantic event union
    payload    TEXT NOT NULL,                      -- JSON-serialised typed event
    created_at TEXT NOT NULL,
    UNIQUE (run_id, seq)
);
CREATE INDEX idx_events_run ON trajectory_events (run_id, seq);
```

The **dual-cursor design** is deliberate. The global `id` orders events across all runs and is the SSE stream cursor (`Last-Event-ID`, `WHERE id > :last_seen`). The per-run `seq` orders events within one hunt and is the ghost-replay cursor (`WHERE run_id = :run ORDER BY seq`). Two consumers, two orderings, one table.

Events are **append-only and immutable**. Payloads are a Pydantic discriminated union (`PlanEvent | ToolCallEvent | ToolResultEvent | ThinkingDelta | DamageEvent | ErrorEvent | ...`) serialised to JSON; the `type` column mirrors the discriminator for SQL-side filtering. Exceptions are not special – they are events whose payload contains a traceback.

Operational settings, applied once at startup: `PRAGMA journal_mode=WAL` (readers never block the single writer – the SSE feed queries while a hunt writes) and `PRAGMA busy_timeout=5000` (brief contention waits instead of throwing). Driver: `aiosqlite`.

Derived stores (the found-jobs table, dedupe hashes, prey pen status) live in adjacent tables maintained transactionally with their originating events. They are queryable conveniences; the log remains the source of truth, and any derived table can be rebuilt by replaying the log.

> **Reconciliation note (logged in the frontend spine): the runs ⊕ overlay tier.** The frontend assembler (`viewstate.build_viewstate`) overlays each run's `territory`/`outcome` — and a per-territory tier (the latest run per territory) — from the `runs` table onto the pure trajectory projection, exactly as the pen tier overlays verdict status from `pen_events`. This is invariant 2's "tables transactionally maintained alongside it" clause applied, **not** a new event: terminal decisions still emit no trajectory event (the Pillar 2/4 reconciliation notes stand), and the pure reducer (`view.py`) never reads a table — the overlay lives in the assembler only. One deferral, pinned by test (`test_ghost_cursor_stamps_current_outcome_is_a_documented_deferral`): the ghost (per-run `seq`) cursor stamps the run's *current* outcome, not the outcome as of the scrubbed position — revisit when ghost replay gets a UI. Extended (4a): each run's budget ceilings (`cost_ceiling_usd`, `max_iterations`) are recorded on its `runs` row at start — write-once input facts in the invariant-6 spirit (snapshot now, reconstruct never: a ghost replays under the caps it actually ran under) — and served through this same overlay. Extended (4b): the daemon spend ceiling and the schedule's territory list enter the projection as INJECTED `finalize` inputs — the clock's category under invariant 5 (explicit, never-stored config; not folded, not persisted) — and the territory tier becomes schedule ∪ runs-seen, with a dormant tile (`latest_outcome=None`, `last_started_at=None`) for every scheduled-but-never-hunted territory.

### The Justification (The Why)

One data structure serves four consumers identified during design: the live UI feed, reconnect resynchronisation, the agent's own working-memory context, and the ghost-run audit trail. Event sourcing is not adopted as fashion – it is the minimal structure that serves all four without duplication.

Durability before intelligence is a wallet decision: once `brain()` is paid API calls, a crash at step 9 of a 10-step hunt must not force re-paying for steps 1–8. Durability buys the receipt; payload completeness (invariant 6) buys *resume* and *replay*.

SQLite specifically: zero operational surface (no container, no port, no credentials), a single file whose backup strategy is `cp`, transactional appends measured in microseconds, and concurrency semantics (one writer, many readers under WAL) that exactly match the system's shape. For a single-process, single-user, local-first daemon, SQLite is not the compromise option – it is the correct option.

### The Counter-Options (The Alternatives)

**PostgreSQL.** The default 'serious' choice: true multi-writer concurrency, network access, richer types, mature migration tooling.

**Kafka / Redpanda / Redis Streams.** Purpose-built append-only logs with native consumer-offset semantics, replay, and fan-out.

**Vector databases (Qdrant, Chroma, pgvector) as trajectory store.** Store events as embedded documents; retrieve by similarity.

**JSONL flat files.** One file per run, one JSON object per line. Maximum simplicity.

### The Rejection (Why Not Chosen)

**PostgreSQL** adds a network hop, a running service, connection pooling, and migration ceremony to buy multi-process write concurrency the system does not have – there is exactly one writer process by design (invariant 7). The honest swap trigger: if RexHunter ever becomes multi-process (separate worker pool) or needs remote access, Postgres wins, and the repository layer exists so that swap touches one module. Until that trigger fires, Postgres is operational weight with no payoff.

**Kafka-class systems** solve fan-out and offsets at a scale of thousands of consumers across machines. The prototype baseline demonstrated that a consumer offset is an integer (`sent`) and is now a `WHERE id > ?` clause. Importing a distributed log to replace one indexed column is the definition of résumé-driven architecture.

**Vector DBs as the trajectory store** misunderstand the queries. Trajectory access is ordered and exact ('events of run X in sequence', 'everything after id 412') – relational queries. Embeddings answer similarity questions, which trajectories never ask. A vector index may *later* join the system as a derived index over job postings (semantic dedupe, match scoring) – derived, rebuildable, never authoritative.

**JSONL files** lose transactional pairing with the `runs` table, indexed cursor queries, and safe concurrent reads during writes. They are fine for export, wrong for the live store.

---

## Pillar 2 – The Hand-Rolled Loop & Tool Harness

### The Architecture (The What)

The agent loop is owned code, roughly:

```
while not done:
    context  = assemble_context(run_id)        # the run's conversational events: every turn, no window
    decision = await brain(context)            # returns ToolCallDecision | HuntComplete | NeedsHelp
    match decision:
        case ToolCallDecision():
            args   = validate(decision)        # Pydantic boundary - invalid args never execute
            result = await execute(decision.tool, args)   # timeout + retry policy per tool
            append_event(ToolResultEvent(...))
        case HuntComplete():
            done = True
        case NeedsHelp():
            park_and_persist(...)              # see Pillar 4
```

Tools are plain async Python functions registered through a `@rex_tool` decorator that reads the Pydantic-typed signature and derives the JSON schema via `model_json_schema()`. One definition yields three artifacts: the schema sent to the LLM, the validator the arguments pass through, and the handler that executes. Schema drift between declaration and implementation is structurally impossible.

The harness owns an explicit error taxonomy: retryable (network blips, 429s, transient 5xx) versus fatal (validation failures, unknown tools, budget exhaustion), with per-tool timeout and retry budgets. Every transition – plan, dispatch, result, retry, damage, abort – is appended as a typed event before anything else happens (invariant 1). Concurrent hunts run inside a bounded task group; a hung tool is cancelled at its deadline and recorded, never silently awaited forever.

> **Reconciliation note (logged in `P2.2`): terminal decisions and events.** The pseudocode above ends `HuntComplete` / `NeedsHelp` *without* appending an event, recording the outcome on `runs.outcome` (a transactionally-maintained companion, invariant 2) — matching Pillar 1's pattern of closing runs through the `runs` table. Pillar 4's prose, however, says "the hunt logs `HuntCompleted` and exits cleanly," implying a terminal *event*. These disagree. `P2.2` ships the **no-event** form (terminal decisions touch only `runs.outcome`; `NeedsHelp → outcome="needs_help"`, which collapses to `aborted` trivially later). **Settled in `P4`:** terminal decisions emit **no** event — the run closes through `runs.outcome`, and a completed hunt's durable trace is the `PreyCapturedEvent`(s) of its catch (an empty catch leaves only `runs.outcome`). Pillar 4's prose is corrected to match (see its `P4` reconciliation note).

> **Reconciliation note (logged in `W3.3`): the whole conversation, read narrowly.** No window is taken: the model gets the whole conversation, every turn sent back as stored (Darie, 17 Nov 2026). Before each brain attempt the loop reads only the run's `tool_call`, `tool_result`, `error` and `usage` events (`db.read_context`, a type filter in SQL): the types `brain.project_messages` turns into `messages` and the per-run spend fold reads. Revisit when a hunt call's `input_tokens` exceeds 100,000 or `max_iterations` is raised above 50.

> **Reconciliation note (logged in `W3.4`): a budget abort appends no event.** A per-run "cost ceiling" abort and a "daemon spend ceiling" abort inside a hunt, each checked before every brain attempt, close the run through `runs.outcome` (`aborted`) with that `abort_reason` and append no trajectory event; a launch the daemon ceiling refuses (`scheduler._bounded_hunt`) starts no run, so it writes no row and no event. "Every transition … abort … is appended as a typed event" (the taxonomy paragraph above) is read here as the `P2.2` note reads terminal decisions: the spend that tripped a ceiling is already in the log as UsageEvents (invariant 5), the per-run ceiling the run ran under is on its row (`runs.cost_ceiling_usd`), and the abort is recorded where every run's end is, `runs.outcome` and `abort_reason`. A "max iterations" abort (`loop._drive`, once `max_iterations` turns have run with no terminal decision) closes its run the same way: `runs.outcome` `aborted` with that `abort_reason`, and no trajectory event.

> **Reconciliation note (logged in `P2.4`): a tool result is stored raw and shown derived.** A board tool returns the HTTP body as it arrived, and `ToolResultEvent.raw_response` stores it unchanged (invariant 6). Before it returns, the tool validates the same bytes (invariant 3). It reads only the fields it uses and ignores the ones it does not model, as the brain's envelope does. A missing, renamed or retyped field, or a body that is not valid UTF-8, is a fatal error. The model never reads those bytes. Each brain call renders the result again from the stored bytes, through the tool's own view (invariant 5). A tool that registers no view keeps today's rendering: the bytes decoded as UTF-8, with any invalid byte shown escaped. A failed tool attempt's `ErrorEvent` now carries the response bytes too, and a tool retry waits at least the board's `retry-after`, cut to `RETRY_AFTER_CAP_S`. The board client sends GET only, and no code path builds any other method (invariant 4).

### The Justification (The Why)

Two reasons, one practical and one strategic.

Practical: **the loop is the observability surface.** Because every state transition is code we wrote, emitting the trajectory event is one line at the site of the transition – not an instrumentation callback bolted onto someone else's control flow. The terrarium's hunt log, the ghost replays, and the agent's context window all consume the same events the loop naturally produces. Debugging means reading ~150 lines of our own Python.

Strategic: this project exists to convert evaluation expertise into demonstrated core engineering. 'I hand-rolled the agent loop, the tool contract enforcement, and the trajectory store' is the portfolio claim; delegating those three things to a framework deletes the claim.

### The Counter-Options (The Alternatives)

**LangChain (AgentExecutor / AgentRunnable).** The incumbent; enormous integration catalogue, chains, callbacks.

**LangGraph.** Graph-structured agent runtime with checkpointing, interrupts, and durable state – genuinely well-designed.

**CrewAI.** Role-based multi-agent orchestration ('researcher agent', 'writer agent') with built-in delegation patterns.

**PydanticAI.** Typed-first agent framework from the Pydantic team; philosophically the closest neighbour.

### The Rejection (Why Not Chosen)

**LangChain** inverts the abstraction this system needs. Its control flow is opaque by default; recovering 'what exactly was sent to the model and what came back' requires the callback/tracing system – instrumenting from outside what an owned loop emits from inside. Prompt assembly is hidden behind chain composition, which is precisely the surface a hand-rolled system must own. Validation failures surface as framework exceptions distant from the Pydantic boundary that should have caught them. The historical API churn is a secondary cost; the primary cost is observability by archaeology.

**LangGraph deserves an honest rejection, because it is good.** Its checkpointer and `interrupt()` solve real problems – specifically the problems Pillars 1 and 4 solve. That is exactly why it is rejected: adopting it would outsource the durable-state and pause machinery this project exists to teach, and its checkpoint store would become a second source of truth competing with the event log, violating the projection law. The unvarnished version: at a company, with deadlines, LangGraph would be a defensible choice. For this build, it amputates the learning objective. Knowing LangGraph's design well enough to explain why we rebuilt its core by hand is the interview asset.

**CrewAI** operates at the wrong abstraction level entirely: role-play prompt scaffolding over a loop, with weak typing at the boundaries and 'collaboration' implemented as prompt concatenation. RexHunter is one agent with strict contracts, not a troupe.

**PydanticAI** is rejected with respect rather than criticism – it embodies the same validate-at-boundary philosophy. But its agent loop and tool registry are the ~150 lines whose construction is the point. Post-build, reimplementing one hunt in PydanticAI as a comparison benchmark is a worthwhile exercise, not a threat.

---

## Pillar 3 – Real-Time Consciousness Streaming

### The Architecture (The What)

The pipeline: **hunt task → SQLite append (write-ahead) → in-process broadcast hub → SSE endpoint → browser projection.**

The broadcast hub is a small object holding one bounded `asyncio.Queue` per connected viewer. After the database commit returns the new global event id, the event envelope is offered to every viewer queue. The hub is *allowed to be lossy* precisely because of the write-ahead rule – correctness lives in the log.

Tab connect/reconnect is **snapshot + catch-up + live splice**: the client fetches a snapshot endpoint (territory states, prey pen, open runs, latest event id), renders instantly, then opens the SSE stream sending that id as `Last-Event-ID`. The server replays `WHERE id > :last_seen` from the log, then splices into the live queue. Monotonic ids make deduplication trivial – the renderer ignores anything ≤ its high-water mark. The browser never sees a gap and never double-applies.

Backpressure policy: **drop-and-resync.** If a viewer's bounded queue overflows (backgrounded tab, sleeping laptop), the hub drops that viewer entirely; the browser's built-in `EventSource` reconnect triggers the snapshot dance. A slow viewer can never block or slow the hunter. Heartbeat comments are emitted every ~15s to keep intermediaries from killing idle connections.

Upstream traffic (verdicts, territory config) is plain HTTP POST – request/response semantics with status codes and idempotency, exactly what actions want.

### The Justification (The Why)

The data flow is fundamentally asymmetric: a continuous firehose downstream, occasional discrete commands upstream. SSE matches this shape natively and brings three free gifts: it is plain HTTP (debuggable with `curl`, friendly to every proxy), the browser auto-reconnects without any client code, and `Last-Event-ID` is a *protocol-level* resume cursor – the resync mechanism is a standard, not an invention. The snapshot/catch-up/live-splice pattern is the same one used by collaborative editors and market-data feeds; implementing it over SSE + SQLite is the smallest honest version of a pattern with real systems pedigree.

### The Counter-Options (The Alternatives)

**WebSockets.** Full-duplex persistent connection; the reflex choice for 'real-time'.

**Long-polling.** Client holds a request open until data arrives, then immediately re-requests.

**Short polling.** Client asks 'anything new?' on an interval. (The prototype's internal generator effectively did this against a list.)

### The Rejection (Why Not Chosen)

**WebSockets** purchase bidirectional streaming the system does not use – verdicts are rare, discrete, and better served by POST (status codes, retries, idempotency keys come free; a WS message gets none of these without inventing a protocol). The hidden cost is the reconnect-and-resume story: WS has no `Last-Event-ID`, so gap recovery after a dropped connection means hand-rolling sequence acknowledgement – reimplementing SSE's standard feature, badly, on a transport that is also harder to proxy and impossible to `curl`. Swap trigger: if the terrarium ever needs high-frequency client→server streaming (e.g. live joystick control of Rex), revisit. It will not.

**Long-polling** is SSE with extra connection churn and none of the cursor semantics – strictly dominated here.

**Short polling** is acknowledged as the legitimate prototype fallback (it is how the prototype's feed generator watched the list), but at terrarium timescales it forces a bad trade between latency and wasted wakeups, and the UI's 'consciousness stream' feel dies at any polite polling interval.

**Accepted limit:** the in-process hub binds streaming to a single backend process. Horizontal scaling would require external pub/sub (e.g. Redis) between writer and SSE servers. The terrarium is single-user and single-process by design; this limit is accepted and documented rather than pre-solved.

---

## Pillar 4 – The Durable Pause & Human-in-the-Loop

### The Architecture (The What)

Hunts **run to completion** – there is no suspended coroutine waiting days for a click. Captured prey is written to the pen as rows with `status = 'awaiting_verdict'` (each capture a run-scoped `PreyCapturedEvent`, invariant 6); the hunt closes via `runs.outcome` and exits cleanly – no terminal event (see the `P4` reconciliation note below). Rex sitting at the gate is not a paused task – it is *rows in a table with a pending status*.

The verdict is a state machine on the prey row:

```
awaiting_verdict --FEAST--> feasted    (enqueues draft_pitch job; pitch lands as draft for human editing)
awaiting_verdict --RELEASE--> released (rejection reason recorded - labelled data for future scorer tuning)
awaiting_verdict --AMBER--> ambered    (shelved with provenance; can return to awaiting_verdict)
```

Each verdict POST is an idempotent transition: a status guard (`UPDATE ... WHERE status = 'awaiting_verdict'`) makes double-clicks and replayed requests harmless. Follow-up work (pitch drafting) is enqueued as a job row, picked up by the same background machinery as hunts – the verdict handler itself does no LLM work.

For genuinely mid-run interventions with short horizons (Cracked Earth schema-drift emergencies), the **park-and-persist hybrid**: the run first appends a durable `awaiting_intervention` event, *then* awaits an in-memory `asyncio.Future` with a timeout. A click within the window resumes hot from RAM; a timeout or process death closes the run at the durable checkpoint, and the territory shows cracked earth until attended. Fast path in memory, truth on disk.

The Tiny Arms law (invariant 4) completes the design: no registered tool can submit, send, or apply. The human verdict is not a confirmation dialog over an action the agent could take – it is the only path by which certain state transitions can occur at all.

> **Reconciliation note (logged in `P4`): what `P4` built, and what it deferred.**
> *Verdict as event, not just a row mutation.* The state machine above is implemented log-first. Each verdict appends a typed `VerdictEvent` to a dedicated, **non-run-scoped** `pen_events` log — a verdict arrives after the hunt has exited, from the POST handler, so it cannot be a trajectory event of the closed run without breaking invariant 7 — and `prey.status` (plus `reason`/`provenance`) is the **projection** of those events, maintained transactionally and rebuildable by folding them. This keeps Pillar 1's "any derived table is rebuildable from the log" *whole* rather than carving an exception for the pen. The status guard (`UPDATE ... WHERE status = <source>`) is still the idempotency mechanism, and a FEAST's `draft_pitch` enqueue rides the **same transaction** as the flip + event (exactly-once, even under a concurrent double-FEAST). `prey`/`pen_events`/`jobs` are deliberately **multi-writer** (hunt captures, POST verdicts, worker drains) — invariant 7's single-writer rule binds per-run *trajectory* only.
> *Terminal decisions emit no event* (settling the Pillar 2 note): completion's durable trace is the capture events plus `runs.outcome`.
> *Park-and-persist is deferred.* `P4` ships the prey-pen verdict machine (Feast/Release/Amber, the durable-table half) and its crash-equivalence gate. The **park-and-persist hybrid** of the paragraph above — the in-RAM `asyncio.Future` hot path for short-horizon mid-run interventions — is a separate, harder mechanism, **deferred to a later increment** and not part of the `P4` gate. DoD #4 therefore splits: its prey-pen clause is `P4`; its park-and-persist clause lands with that follow-up.

> **Reconciliation note (logged in `P2.4`): catch by reference.** `hunt_complete` names its catch as `{board, posting_id}` references. Capture resolves each reference against the run's own `read_posting` results, and each resolved posting is penned with the board's bytes as `raw_posting`. A reference the run never read appends an `ErrorEvent` (`<capture>`) and is not penned, and a posting already in the pen, in any status, is not penned again. So the pen holds only postings whose bytes are in the log. `PreyCapturedEvent` gains `board` and `posting_id`, and the pen card's label is derived from `raw_posting`.

> **Reconciliation note (logged in `P4.1`): park-and-persist on drift.** A board body that fails the board boundary raises `DriftError`, a `FatalToolError`. With park on, the loop logs the fatal `ErrorEvent` as before, then appends `AwaitingInterventionEvent` with the tool, the error and the window, and awaits an in-memory `Future` for that window. `POST /intervention` sets it to `resume` or `end`, and the run's own task appends `InterventionEvent` with the resolution (invariant 7). On `resume` the loop goes on, and the model sees its failure as the `is_error` tool_result the projection already gives it. An `end`, the window passing, a shutdown and a crash each close the run at the checkpoint as `needs_help`, told apart by `abort_reason`: "ended at intervention", "intervention window passed", "daemon shutdown while parked" and "process ended while parked". The boot sweep reads a run's last event to tell a parked run from a crashed one. Park is off unless a caller sets a window: the daemon reads `PARK_WINDOW_S`, 120 s by default, while the wave harness and the replays set none, so gym-drift still scores `aborted` / "tool failure". Only drift parks: the model's `needs_help` stays terminal, and parking on it, with a human's guidance text, is a later slice. "Until attended" is literal since `P4.2`: a parked run that closes with no click (the window, a shutdown or a crash) holds its territory, and the scheduler starts no run there until a human's Attend click writes a row to `attention_events`. The hold is derived from the log at each tick, so it survives a restart.

### The Justification (The Why)

A verdict can take three days; the process will restart dozens of times in that window (deploys, reboots, Ctrl-C during development). Any design holding workflow state in RAM dies at the first restart. The durable-state design has **crash-equivalence**: a restart is indistinguishable from a moment of inactivity, because all state that matters was already in the database. This is the central insight of durable-execution systems (Temporal, Restate) – 'pause' is not a property of a coroutine; it is a workflow state at a persistence boundary – implemented here at hand scale. Asking 'how do I hold an async task in mid-air' was the wrong question; 'where is the durable state boundary' is the right one, and answering it by hand is the senior-engineer move this pillar exists to practise.

The reason-coded RELEASE verdict is a quiet second payoff: every rejection is a labelled preference example, accumulating training data for match-scorer tuning as a side effect of normal use.

### The Counter-Options (The Alternatives)

**RAM-held `asyncio.Future` / `Event`.** The textbook pattern: park the coroutine, resolve the future from the POST handler.

**Temporal (or Restate / durable-execution engines).** Workflow-as-code with transparent persistence of execution state; `await human_signal()` survives restarts natively.

**Celery + result backend.** Classic task queue with state in Redis/DB.

**LangGraph `interrupt()` + checkpointer.** Framework-native HITL pause.

### The Rejection (Why Not Chosen)

**Pure Futures** fail on horizon: they evaporate on restart, leak on abandoned verdicts, and cannot survive a deploy. The pattern is retained *only* for the short-horizon hot path inside park-and-persist, where the durable checkpoint underneath makes the in-memory loss harmless. Knowing the pattern and knowing its blast radius are both required.

**Temporal** is the correct answer at company scale and the rejection is purely contextual: it requires an external cluster (or cloud dependency) to run a single-user terrarium, and – the recurring theme – it abstracts exactly the durable-boundary thinking this pillar exists to internalise. Building the hand version is what makes Temporal's value articulable later.

**Celery** models 'run this task', not 'this workflow is waiting on a human'; pause semantics would be bolted onto a tool designed for fire-and-forget execution, with workflow state smeared between broker, backend, and application tables.

**LangGraph interrupts** are rejected by inheritance from Pillar 2: adopting the checkpointer for pauses creates the second source of truth the projection law forbids.

---

## Pillar 5 – The Brain Socket & Modern LLM Integration

### The Architecture (The What)

`brain()` sits behind a small provider-agnostic protocol; the loop never imports a vendor SDK. The adapter (`brain.py`) is built on the Anthropic SDK used in **raw mode** (`with_raw_response` / `with_streaming_response`): the SDK owns the endpoint, the auth headers and the status-to-exception mapping, while the provider's raw bytes still reach the hand-rolled SSE assembler and `parse_decision` unchanged – point 3's single boundary, and invariants 3 and 6, are untouched (the SDK's typed layer is deliberately not used: it re-serialises the signed thinking block, which the verbatim echo forbids). SDK retries are off (`max_retries=0`): the loop owns every retry and logs each attempt as its own `ErrorEvent`, and the adapter translates SDK and transport errors into one provider-neutral error the loop classifies. One exception: the SDK wraps every exception raised while it sends, so a failure there that is not a network error (a bug in a transport, a body that will not decode) is not translated – it is re-raised to the loop's `<loop>` catch-all, exactly as before the SDK. Per call:

1. **Tools** are presented as JSON schemas *generated* from `@rex_tool` signatures (`model_json_schema()`) – never hand-written. The schema the model sees, the validator the arguments pass, and the executing function are one definition.
2. **Native tool calling**: the provider returns a typed `tool_use` block (name, structured arguments, `tool_use_id`). No text parsing exists anywhere in the path. The `tool_use_id` is stored on both `ToolCallEvent` and `ToolResultEvent` – the provider's own correlation key doubles as the log's pairing key.
3. **The edge boundary**: the raw provider response is validated into the decision union (`ToolCallDecision | HuntComplete | NeedsHelp`) at one line. Validation failure is a typed `ErrorEvent` with the raw payload attached (invariant 6) – diagnosable from the ghost replay, never a mystery string.
4. **Structured outputs / constrained decoding** for extraction tasks (`extract_requirements → JobRequirements`): where supported, the provider's constrained decoding makes schema-violating output unrepresentable, converting 'parse and pray' into 'cannot be wrong by construction'. Where unsupported, the fallback is validate-and-retry with a hard retry budget – never regex.
5. **Streaming**: provider deltas arrive over SSE (the same protocol the terrarium speaks to the browser – the system is an SSE relay end to end). Thinking deltas are appended as `ThinkingDelta` events – write-ahead, then broadcast – rendering Rex's actual chain of thought as the live hunt feed. **Display streams; execution waits**: partial tool-call JSON is rendered for suspense but a tool executes only when its block is complete and validated.
6. **Budget guards**: token and cost accounting are recorded per event; runs carry a max-iteration circuit breaker and a cost ceiling, both enforced by the loop, both visible as the HP/stamina mechanics in the terrarium.

### The Justification (The Why)

The governing principle: **LLM output is untrusted input.** It is probabilistic text from a network service and deserves exactly the suspicion given to scraped HTML – which means validation at the network edge, with everything inside the boundary statically typed. Native tool calling and constrained decoding move correctness from 'prompt persuasion' (probabilistic) to 'protocol guarantee' (structural). Failures then surface at one known line with the raw payload attached, instead of as regex mismatches three functions deep. The thinking-token relay is the same justification wearing the game's costume: the hunt log stops being flavour text *about* the brain and becomes a window *into* it, at zero additional architecture because the event pipeline already existed.

### The Counter-Options (The Alternatives)

**Prompt-begging + regex.** 'Respond ONLY in JSON' in the system prompt; extract with `re.search`; retry on failure.

**Instructor-style validate-and-retry loops.** Pydantic validation with automatic re-prompting on failure – philosophically aligned with this design.

**Framework output parsers (LangChain `OutputParser` family).** Parsing and fixing logic encapsulated in chain components.

**Raw JSON mode without schema.** Provider flags guaranteeing syntactic JSON, with shape unenforced.

### The Rejection (Why Not Chosen)

**Prompt-begging + regex** is probabilistic correctness: it degrades silently under model updates, partial matches produce plausible-but-wrong extractions (the worst failure class – wrong data that looks right), every retry burns paid tokens, and free-text parsing is an injection surface (a job posting containing instruction-shaped text gets interpolated into prompts whose output is then trusted). In a system whose inputs include arbitrary text from the public internet, the parsing layer must be a wall, not a sieve.

**Instructor** is rejected gently – it *is* validate-at-boundary, and was the right pattern before native support matured. Native constrained decoding supersedes its retry loop wherever available (guaranteed beats retried); where it isn't, our fallback reimplements instructor's core in a few owned lines rather than adopting a dependency for them.

**Framework output parsers** inherit Pillar 2's rejection: they relocate the validation boundary into opaque framework internals, where failures surface as framework exceptions far from the edge.

**Raw JSON mode** guarantees validity, not conformity – syntactically perfect JSON in the wrong shape still crashes the typed core. Schema-bound modes exist; use them.

---

## Known accepted limits & swap triggers

| Limit | Accepted because | Revisit when |
|---|---|---|
| Single process, in-process hub | Single-user terrarium | Multiple backend processes or remote viewers |
| SQLite single-writer | One hunt scheduler owns all writes | Worker-pool architecture → PostgreSQL |
| Lossy broadcast hub | Log is truth (invariant 1) | Never – this is the design, not a debt |
| No auth on the local UI | localhost-only daemon | Any network exposure beyond localhost |
| Live adapters limited to public ATS APIs (Greenhouse/Lever) | ToS-compliant, stable contracts | Never scrape ToS-prohibited boards |
| The gym and the board parsers follow the Greenhouse and Lever docs as re-read on 27 Nov 2026 | Live boards are hunted from `P5.1`; a body that fails the boundary aborts its run with the bytes kept | A live response fails the board boundary |
| Tier 2 scores gym boards only, against marks the gym's author planted | A live posting carries no mark, so live hunts go unscored | A tier with human labels is defined |
| A parked run keeps its concurrency slot and its connection for the window | At most one gym territory drifts, and the window is short | Parked runs can reach `MAX_CONCURRENT` at once |
| A click lives only in memory until the parked run records it | A process that dies in between closes the run at its checkpoint on the next boot | A click is lost |
| A territory released by Attend hunts at its next deadline | Gym intervals are 30 s, and live boards are read once a day | A human needs a hunt at once after attending |
| The catch-target fix is shown on live rounds that carry no marks | The gym's two eval boards did not reproduce the failure under the first prompt | A gym board reproduces it (for example a board with no prey), or a tier with human labels scores live rounds |

## Build sequence (canonical)

The one place the build order lives. Slices are **ordered top-to-bottom, earliest first**; the
next slice to build is the earliest one not yet marked done in the projections. Each slice is
identified **only by its slice-ID** — `P<pillar>`, pillar-keyed so the integer is stable
architectural identity that is never renumbered — **and its name.**

**Naming rule (binds the whole scheme):** *never refer to a slice by a build-order number.* A
bare position like "slice 3" collides with `P3` the instant the prefix is dropped — which is how
the original three-way numbering drift began. Refer to a slice by its slice-ID, or relationally
("the slice after `P2.2`"). This list therefore carries **no order integers** — order is row
position, not a number.

This list is **status-free**: it is the stable plan, and by the projection law (invariant 2,
applied to the docs) status is never stored here, only derived downstream. Live status lives in
its two projections — `CLAUDE.md` (current working position) and `README.md` (public
done/planned) — both of which reference these slice-IDs and never restate the order as integers.

| Slice | Pillar | Gate |
|-------|--------|------|
| Prototype baseline — FastAPI lifespan + loop + SSE + in-memory list | — | — |
| **`P1` · Persistence** — SQLite WAL event log (`runs`, `trajectory_events`) | 1 | DoD #1 |
| **`P2.1` · Typed events** — discriminated-union model + validation boundary | 2 | `tests/test_events.py` (sub-gate of DoD #2) |
| **`P2.2` · Loop & tool harness** — agent loop + `@rex_tool` registry + error taxonomy | 2 | DoD #2 |
| **`P2.3` · Hunt scheduler** — concurrent-hunt orchestration + per-territory deadlines | 2 | DoD #2 under concurrency (invariant 7) |
| **`P4` · Durable pause & HITL** — `awaiting_verdict`, Feast/Release/Amber machine | 4 | DoD #4 |
| **`P5` · Brain socket** — provider-agnostic LLM, native tool calling (paid) | 5 | DoD #5 |
| **`P3` · Streaming hub** — per-viewer broadcast queues, `Last-Event-ID` resume | 3 | DoD #3 |
| **`P2.4` · Gym board** – a mock board in Greenhouse and Lever shapes with injected hazards, the `list_postings` and `read_posting` tools, and catch by reference | 2 | DoD #2, gym clause |
| **`P2.5` · Gym eval, tier 2** – a mimic board, a score folded from a run's log against the gym's planted marks, and a one-wave harness | 2 | DoD #2, eval clause |
| **`P5.1` · Live boards** – prompt caching with its tokens counted, a rolling-day daemon budget, a wrap-up notice before a run's last call, and the Greenhouse and Lever adapters on live boards behind a host allowlist | 5 | DoD #5, live clause |
| **`P4.1` · Park-and-persist** – a hunt that meets schema drift records that it waits, then waits in memory up to a window for a human's click; a click resumes it hot, and past the window, at shutdown or after a crash it closes at that checkpoint | 4 | DoD #4, its park-and-persist clause |
| **`P5.2` · Catch target** – the gym prompt defines prey and allows an empty catch; two eval boards, gym-adjacent and gym-ledger, whose decoys are AI-titled roles that are not engineering | 5 | DoD #5, catch-target clause |
| **`P4.2` · Attention record** – a parked run that closes with no human click holds its territory from hunting until a human attends; the attention is a durable record, not run-scoped | 4 | DoD #4, its park-and-persist clause |

Order is **dependency order, not pillar order.** `P3` (Streaming) sits last because the
prototype's naive SSE feed covered it while the rest was built; the real broadcast hub was
deferred to the end and is now built (retiring that poll). Its pillar identity (3) is fixed
regardless of build position. The gate column points at the per-pillar
Definition-of-done below — and `DoD #N` is itself pillar-keyed (`P3` → `DoD #3`), so a gate can
never drift from its slice.

**`P2.3` bundles two concerns** under one slice: (a) **concurrent-hunt orchestration** — the
bounded task group, squarely Pillar 2 and the concrete enforcement of invariant 7; and (b)
**per-territory deadline timing** — operational scheduling with no native pillar, parked in
Pillar 2. It is a **candidate to decompose into two slices when built**; kept as one until the
work proves the seam.

**`P2.4` is the first product slice.** It builds the gym that `board/` was planned for: a FastAPI app the board client reaches in-process through httpx2's `ASGITransport`, so tests and the daemon hunt it with no port and no network. Its surface is two tools, so it sits under Pillar 2; it also changes how Pillar 4 captures prey. The gym's catalogue marks each posting as prey or decoy. The gym never serves that mark, so a later eval can score a hunt against it.

**`P2.5` is eval tier 2.** It scores a hunt's catch against the gym's planted marks, one territory at a time, offline from the run's own log. The score is derived and never stored (invariant 5). A mimic board puts AI words in its decoys' titles and keeps the truth in the description, so it separates judgement from a title filter. The scripted keyword baseline is the floor. A wave hunts each territory once into a fresh log, because a posting already in the pen is not penned again. The slice sets no pass threshold.

**`P5.1` takes Rex to live boards.** Part A readies the spend guards on the gym: live requests ask for prompt caching and every fold counts the cache tokens, the daemon's budget is a rolling 24 h, and a run near its ceiling or its last iteration gets one wrap-up notice so it can still catch what it read. Part B adds the live Greenhouse and Lever boards: the board client reaches only the allowlisted public ATS hosts, by GET; a daemon hunts the gym or the live boards, never both; and each territory's next hunt is derived from the log, so a restart does not re-hunt every board. Live hunts are unscored.

**`P5.2` sets the catch target.** The first gym prompt asked Rex to catch "the postings worth a human's verdict", and on live boards that let it catch roles that name AI or sit next to it without building, evaluating or operating ML or LLM systems; its thinking said why ("I'd rather be inclusive here and let a human make the final call"). The prompt now defines prey as a role whose day-to-day work is building, evaluating or operating machine-learning or LLM systems. A role that only names AI, only uses AI tools, or is general software or infrastructure work is not prey, even when it seems borderline, and an empty catch is right when a board holds no prey. Two eval boards came first, each meant to show the failure before the fix: gym-adjacent, whose AI-titled decoys speak of models and LLMs, and gym-ledger, whose few prey hide behind plain titles. The live model passed both clean under the first prompt, so the live rounds of 30 Nov and 1 Dec 2026 are the red, and the two boards stay as regression guards. Personal criteria such as location and seniority stay out of the public prompt.

## Definition of done per pillar (test-first)

1. **Log:** `kill -9` mid-hunt → restart → every pre-kill event queryable; dangling `outcome IS NULL` runs detected and marked `'crashed'` at boot.
2. **Loop:** a tool that raises, a tool that hangs past timeout, and an LLM returning an unknown tool name each produce typed events and a clean run outcome – never an unhandled exception escaping the loop. **Gym clause (`P2.4`):** on the gym, schema drift, a rate-limit storm, mojibake and a pagination trap each produce typed events that carry the board's raw bytes, and each run ends in a typed outcome. Only a posting the run itself read reaches the pen, and the pen stores the board's bytes for it. **Eval clause (`P2.5`):** the recorded runs of 26 Nov 2026 replay with no network and score exactly as pinned. On the mimic board the baseline catches 2 prey and 4 decoys. A wave hunts each territory once into a fresh log and stops.
3. **Streaming:** two tabs render identical feeds; a tab closed for a full hunt reopens with zero gaps and zero duplicates; a viewer with a full queue is dropped without slowing the hunt.
4. **Pause:** restart the process with prey in the pen → verdicts still work; double-clicking FEAST is a no-op; park-and-persist resumes hot within the window and checkpoints cleanly past it.
5. **Brain:** replaying a recorded run's raw payloads through the parsers requires no network and reproduces identical events; a malformed provider response becomes an `ErrorEvent` carrying the raw payload, with the run ending in a typed outcome. **Live clause (`P5.1`):** a live request carries the cache field, and its cache tokens fold into both ceilings; the daemon's budget folds a rolling 24 h; a run near its ceiling gets one wrap-up notice, and its conversation stays append-only; the board client refuses any host outside the allowlist and any method but GET; the recorded runs of 20 and 26 Nov 2026 replay unchanged. **Catch-target clause (`P5.2`):** the gym prompt carries the prey definition and allows an empty catch; every pinned request body that holds it is re-pinned in one commit, the sniff bodies stay byte-identical, and the recorded runs replay unchanged; gym-adjacent and gym-ledger score offline against their planted marks, with the keyword baseline's floors pinned.

---

*This document is the North Star. Deviations are allowed – silently undocumented deviations are not. When reality teaches us something this spec got wrong, the spec gets the update and the commit message gets the story.* 🦖
