"""FastAPI host: lifespan-launched hunt daemon + SSE feed projected from the log."""

import asyncio
import logging
import os
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite
import httpx2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rexhunter import db, render, scheduler, stub, verdicts, viewstate, wiring
from rexhunter.board import live
from rexhunter.board.catalogue import GYM_CATALOGUE
from rexhunter.board.client import BoardClient
from rexhunter.board.gym import build_gym
from rexhunter.board.live import live_client
from rexhunter.board.tools import GYM_SYSTEM_PROMPT, gym_seed
from rexhunter.brain import provider
from rexhunter.config import env_float, env_int
from rexhunter.events import AttentionEvent, Verdict, VerdictEvent
from rexhunter.hub import Envelope, Hub
from rexhunter.loop import COST_CEILING_USD
from rexhunter.parking import PARK_WINDOW_S, Choice, Parking
from rexhunter.scheduler import run_scheduler

DB_PATH = os.environ.get("REXHUNTER_DB", "rexhunter.db")

logger = logging.getLogger("rexhunter")


def _daemon_spend_ceiling_usd() -> float:
    # ONE source for the daemon ceiling: the lifespan's scheduler gate and the board's injected
    # HP denominator (get_viewstate) both read this, so the enforced cap and the displayed cap
    # can never drift.
    return env_float("DAEMON_SPEND_CEILING_USD", scheduler.DAEMON_SPEND_CEILING_USD)


def surface_crash(task: asyncio.Task[None]) -> None:
    # A daemon task that dies must die loudly, not leave the server serving a dead stream.
    if not task.cancelled():
        task.result()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    # The board set first (`P5.1`): an unknown REXHUNTER_BOARDS refuses the start before the log
    # is opened. In live mode the board file is read here, once per start (`P5.1d`), so a refusal
    # comes before the log is opened too; gym mode never reads its variable.
    boards = stub.boards_mode()
    live_boards = live.load_live_boards() if boards == "live" else None
    # Boot crash-sweep on its OWN short-lived connection; the scheduler opens one connection
    # per hunt (invariant 7), so the lifespan shares no connection with it and spawns it once.
    sweep = await db.connect(DB_PATH)
    try:
        parked, crashed = await db.sweep_open_runs(sweep)
        if parked:
            logger.warning("boot: closed %d parked run(s) at their checkpoint", parked)
        if crashed:
            logger.warning("boot: marked %d dangling run(s) as crashed", crashed)
        # The jobs analogue: a job left 'running' from a prior process is requeued, not stranded.
        requeued = await verdicts.requeue_running_jobs(sweep)
        if requeued:
            logger.warning("boot: requeued %d running job(s)", requeued)
    finally:
        await sweep.close()

    # The broadcast hub (ADR pillar 3): the scheduler publishes each committed event to it
    # post-commit (write-ahead, invariant 1), and the heartbeat task keeps idle viewers alive.
    # Stored on app.state so the SSE endpoint can register viewers against it. P3.1 wires it
    # ALONGSIDE the prototype /events poll — that endpoint stays until P3.2 retires it.
    hub = Hub()
    app.state.hub = hub
    # The parked runs of this process (`P4.1`): the scheduler's hunts wait in it, and
    # `POST /intervention` fills it, as `publish` and `notify` reach the hub.
    parking = Parking()
    app.state.parking = parking

    # The set's config: `stub.daemon_config()` for the gym (the seam the lifespan gate
    # monkeypatches), or `stub.live_config` over the boards the file gave.
    schedule, stub_brain_for, registry_for, cap, drafter = (
        stub.daemon_config() if live_boards is None else stub.live_config(live_boards)
    )
    # The board client (P2.4, fork client-1): built once here, and closed at shutdown after the
    # hunts drain; the registry is built over it. `/viewstate` reads this start's schedule from
    # `app.state.schedule` and builds no client. One board set (`P5.1`): over the in-process gym,
    # the board tools reach no host but the gym; over the network (`provider.live_transport`), the
    # live client reaches only the allowlisted public ATS hosts, by GET.
    board_client = (
        live_client(provider.live_transport())
        if boards == "live"
        else BoardClient(httpx2.ASGITransport(app=build_gym(GYM_CATALOGUE)))
    )
    try:
        registry = registry_for(board_client)
        # Select the daemon's brain by REXHUNTER_BRAIN (the autonomous-spender containment): the
        # stub default routes the config's brain through (`daemon_config`'s, which the lifespan
        # gate patches, or `live_config`'s), while `live` swaps in the STREAMING/THINKING adapter
        # (Unit 3) with the gym prompt and seed (D9), so Rex's reasoning relays to /events.
        # `client` is the paid client's handle (None on stub); we own its close on shutdown.
        brain_for, client = wiring.select_brain_for(
            registry, default=stub_brain_for, system=GYM_SYSTEM_PROMPT, seed=gym_seed
        )
    except BaseException:
        await board_client.aclose()
        raise
    tasks = [
        asyncio.create_task(
            run_scheduler(
                DB_PATH,
                schedule,
                brain_for=brain_for,
                registry=registry,
                max_concurrent=cap,
                max_iterations=env_int("MAX_ITERATIONS", 50),
                cost_ceiling_usd=env_float("COST_CEILING_USD", COST_CEILING_USD),
                daemon_spend_ceiling_usd=_daemon_spend_ceiling_usd(),
                publish=hub.publish,
                notify=hub.notify,
                wrap_up=client is not None,  # the live brain gets the wrap-up notice (`P5.1`)
                # A hunt that meets schema drift parks for a click, this long at most (`P4.1`).
                park_window_s=env_float("PARK_WINDOW_S", PARK_WINDOW_S),
                parking=parking,
            )
        ),
        asyncio.create_task(verdicts.run_job_worker(DB_PATH, drafter=drafter)),
        asyncio.create_task(hub.run_heartbeats()),
    ]
    for task in tasks:
        task.add_done_callback(surface_crash)
    # The territories this start hunts, for `/viewstate`, which never reads the board file. Set
    # just before the `try`, so the `finally` that deletes it runs only after it was set.
    app.state.schedule = tuple(schedule)
    try:
        yield
    finally:
        # Graceful shutdown: cancel every daemon task, then AWAIT to drain. run_hunt's shielded
        # cleanup marks every in-flight run aborted/"daemon shutdown" before the group tears down
        # (a parked one needs_help/"daemon shutdown while parked", `P4.1`),
        # and the worker closes its connection in its finally - no run left outcome IS NULL (which
        # the next boot would mislabel 'crashed', breaking DoD #1), no orphaned task, no leak. If
        # a run's own shutdown write fails, the cancel still propagates and that run alone is left
        # for the boot sweep (R2-RV1).
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task
        # Close the paid client AFTER the scheduler has drained — it drove brain calls on this
        # client, so an earlier close could abort an in-flight request. None on the stub path.
        if client is not None:
            await client.close()
        await board_client.aclose()  # after the drain too: the hunts sent their GETs on it
        del app.state.schedule  # a stopped daemon leaves no schedule for a later /viewstate


# fastapi turns its OpenTelemetry tracing, metrics, logs and operation spans on by default, and
# FASTAPI_OTEL_AUTO_CONFIGURE=true would add OTLP exporters from the environment. Nothing here reads
# them, and the logs would carry exception messages and stack traces, so all five are pinned off.
app = FastAPI(
    lifespan=lifespan,
    telemetry={
        "tracing": False,
        "metrics": False,
        "logs": False,
        "operation_spans": False,
        "auto_configure": False,
    },
)

# The board's CSS/JS live as plain files (7b): SERVED byte-for-byte by Starlette's StaticFiles
# (inside FastAPI — no new dependency), never built/bundled — the no-build rule holds; the split
# only buys real editor/formatter support for the growing skin.
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


# ── SSE stream plumbing (ADR pillar 3): snapshot + catch-up + live splice ──────────────────────


async def catch_up(conn: aiosqlite.Connection, last_seen: int) -> list[Envelope]:
    """Replay the log tail a viewer missed: WHERE id > last_seen, in global-id order — the SSE
    stream cursor (invariant 2). Monotonic ids make this a gapless backfill the caller can dedup
    against its high-water mark. A `brain_exchange` row is left out (W3.3, fork X2): audit bytes
    the hub never publishes either, so the backfill and the live splice carry the same events; the
    ids skip it, and the dedup is by `>`, never by contiguity."""
    async with conn.execute(
        "SELECT id, payload FROM trajectory_events"
        " WHERE id > ? AND type != 'brain_exchange' ORDER BY id",
        (last_seen,),
    ) as cur:
        rows = await cur.fetchall()
    return [Envelope(int(row[0]), str(row[1])) for row in rows]


async def stream_events(
    conn: aiosqlite.Connection, hub: Hub, *, last_seen: int
) -> AsyncGenerator[Envelope]:
    """Catch-up + live splice as one stream of envelopes (the SSE endpoint renders each `.sse()`).

    Register with the hub FIRST so no live event is missed during the backfill, THEN replay the
    log tail (catch-up), THEN drain the live queue — dropping anything at or below the high-water
    mark so an event present in BOTH the backfill and the queue is emitted exactly once
    (monotonic-id dedup: the browser never sees a gap and never double-applies). A heartbeat
    (id=None) passes straight through and never advances the mark.

    Drop-and-resync (ADR line 166): if this viewer's bounded queue overflowed, the hub dropped it
    and sends it nothing further — not even heartbeats. A bare `await queue.get()` would then hang
    forever and the HTTP response would never close, so EventSource would never reconnect (exactly
    what heartbeats exist to prevent). Instead we wait at most two heartbeat intervals: a still-live
    viewer is fed at least one keep-alive per interval, so a timeout with the viewer already gone
    from the hub means we were dropped — END the stream so the browser reconnects into the snapshot
    dance. A timeout while still registered is just an idle terrarium: keep waiting. The finally
    deregisters, so a normal disconnect leaks no queue.
    """
    viewer_id, queue = hub.register()
    try:
        high_water = last_seen
        for env in await catch_up(conn, last_seen):
            yield env
            if env.id is not None:
                high_water = max(high_water, env.id)
        while True:
            try:
                env = await asyncio.wait_for(queue.get(), timeout=hub.heartbeat_interval_s * 2)
            except TimeoutError:
                if viewer_id not in hub:
                    break  # dropped (drop-and-resync): end the stream → EventSource resyncs
                continue  # still registered, just idle: keep the connection open
            if env.id is None:
                yield env  # heartbeat: keep-alive, carries no id, bypasses the dedup
            elif env.id > high_water:
                high_water = env.id
                yield env
            # else: already delivered by catch-up — drop the duplicate (id <= high-water)
    finally:
        hub.deregister(viewer_id)


async def snapshot_state(conn: aiosqlite.Connection) -> dict[str, object]:
    """The reconnect snapshot, rendered from the log (invariant 2): the latest global event id
    (the client's Last-Event-ID seed), open runs, the prey pen, and each territory's latest state.
    A fresh client renders this instantly, then opens the stream from `latest_id`."""
    async with conn.execute("SELECT COALESCE(MAX(id), 0) FROM trajectory_events") as cur:
        row = await cur.fetchone()
    latest_id = int(row[0]) if row is not None else 0

    async with conn.execute(
        "SELECT id, territory, started_at FROM runs WHERE outcome IS NULL ORDER BY started_at"
    ) as cur:
        open_runs = [
            {"id": str(r[0]), "territory": str(r[1]), "started_at": str(r[2])}
            for r in await cur.fetchall()
        ]

    async with conn.execute(
        "SELECT id, territory, posting, status, captured_at FROM prey ORDER BY captured_at"
    ) as cur:
        pen = [
            {
                "id": str(r[0]),
                "territory": str(r[1]),
                "posting": str(r[2]),
                "status": str(r[3]),  # prey.status IS the maintained projection (invariant 2)
                "captured_at": str(r[4]),
            }
            for r in await cur.fetchall()
        ]

    # Territory state derived (not stored, invariant 5): the latest run per territory.
    async with conn.execute(
        "SELECT territory, outcome, MAX(started_at) FROM runs GROUP BY territory ORDER BY territory"
    ) as cur:
        territories = [
            {
                "territory": str(r[0]),
                "last_outcome": None if r[1] is None else str(r[1]),
                "last_started_at": str(r[2]),
            }
            for r in await cur.fetchall()
        ]

    return {
        "latest_id": latest_id,
        "open_runs": open_runs,
        "pen": pen,
        "territories": territories,
    }


class VerdictRequest(BaseModel):
    """The verdict POST body — the one Pydantic boundary the raw request bytes cross (inv. 3)."""

    prey_id: str
    verdict: Verdict
    reason: str | None = None
    provenance: str | None = None


@app.post("/verdict")
async def post_verdict(req: VerdictRequest, request: Request) -> dict[str, bool]:
    """Apply a human verdict (Feast/Release/Amber) as a guarded, idempotent DB transition. There is
    no apply/send/submit tool anywhere in Rex — this POST IS the only path the state can move
    (invariant 4, Tiny Arms). Returns {"applied": False} on a no-op (replay / already-resolved)."""
    conn = await db.connect(DB_PATH)
    try:
        applied = await verdicts.submit_verdict(
            conn, req.prey_id, req.verdict, reason=req.reason, provenance=req.provenance
        )
    except ValueError as exc:  # e.g. RELEASE without a reason — a boundary error, not a 500
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await conn.close()
    if applied:
        # Live-relay the verdict (slice C) so EVERY open board refreshes to the new pen status, not
        # just the acting tab. Post-commit (write-ahead, inv 1); id-less (hub.notify), so the
        # trajectory-id resume cursor is untouched; a reconnecting viewer reads it from /snapshot.
        hub: Hub = request.app.state.hub
        event = VerdictEvent(
            prey_id=req.prey_id, verdict=req.verdict, reason=req.reason, provenance=req.provenance
        )
        hub.notify(event.model_dump_json())
    return {"applied": applied}


class InterventionRequest(BaseModel):
    """The intervention POST body: the one Pydantic boundary its raw bytes cross (inv. 3)."""

    run_id: str
    choice: Choice


@app.post("/intervention")
async def post_intervention(req: InterventionRequest, request: Request) -> dict[str, bool]:
    """A human's click on a parked run (`P4.1`): `resume` or `end` fills the run's in-memory
    Future, and the run's own task records it in the log (invariant 7), so this appends nothing
    and opens no connection. {"applied": False} when the run is not waiting in this process, or
    its wait is over (a second click, a click after the window or after the run closed)."""
    parking: Parking = request.app.state.parking
    return {"applied": parking.resolve(req.run_id, req.choice)}


class AttendRequest(BaseModel):
    """The attend POST body: the one Pydantic boundary its raw bytes cross (inv. 3)."""

    run_id: str


@app.post("/attend")
async def post_attend(req: AttendRequest, request: Request) -> dict[str, bool]:
    """A human attends a territory held by a parked run that closed with no click (`P4.2`): one
    guarded append to `attention_events` (`db.attend`), and the scheduler hunts there again at its
    next tick. No trajectory event and no `runs` write: the run has closed, and only its own task
    ever wrote to it (invariant 7). {"applied": False} when the run holds nothing: it is not its
    territory's newest run, it closed another way, or it was attended already."""
    conn = await db.connect(DB_PATH)
    try:
        applied = await db.attend(conn, req.run_id)
    finally:
        await conn.close()
    if applied:
        # Post-commit (write-ahead, inv 1) and id-less, as a verdict's: every open board repaints,
        # and the trajectory resume cursor is untouched.
        hub: Hub = request.app.state.hub
        hub.notify(AttentionEvent(run_id=req.run_id).model_dump_json())
    return {"applied": applied}


@app.get("/snapshot")
async def snapshot() -> dict[str, object]:
    """Snapshot the terrarium from the log so a fresh client renders instantly, then opens the
    stream from `latest_id` (ADR pillar 3; invariant 2)."""
    conn = await db.connect(DB_PATH)
    try:
        return await snapshot_state(conn)
    finally:
        await conn.close()


@app.get("/events")
async def stream(request: Request) -> StreamingResponse:
    """The live consciousness stream over the real broadcast hub (ADR pillar 3): catch-up + live
    splice, resuming exactly where the client left off. The prototype poll that stood in for this
    is retired. The resume cursor is the `Last-Event-ID` header (set by EventSource on reconnect)
    or, on the first connect, the `?since=` query param the snapshot dance passes."""
    raw = request.headers.get("last-event-id", "") or request.query_params.get("since", "")
    last_seen = int(raw) if raw.isdigit() else 0
    hub: Hub = request.app.state.hub

    async def feed() -> AsyncIterator[str]:
        # Own read connection: under WAL, readers never block the single writer (invariant 7).
        reader = await db.connect(DB_PATH)
        try:
            async for env in stream_events(reader, hub, last_seen=last_seen):
                yield env.sse()
        finally:
            await reader.close()

    return StreamingResponse(feed(), media_type="text/event-stream")


@app.get("/viewstate")
async def get_viewstate() -> HTMLResponse:
    """The server-rendered game board (ADR invariant 2): build_viewstate folds the log into a
    ViewState, render draws it. The browser re-fetches this on each SSE tick — a dumb painter, never
    re-running the reducer. The injected inputs (inv 5) enter HERE: the live clock, the daemon
    ceiling (the SAME env read the lifespan enforces), and the schedule's territory list:
    `app.state.schedule`, which the lifespan stored at its start from the config it built
    (`stub.daemon_config`, patched or not, or `stub.live_config`), so the live board file is never
    read here (`P5.1d`). With no lifespan running, `stub.daemon_config()` gives it. Never inside
    project. The daemon's spend window enters here too: the one `run_scheduler`'s gates fold
    (`P5.1`)."""
    started: tuple[str, ...] | None = getattr(app.state, "schedule", None)
    schedule = tuple(stub.daemon_config()[0]) if started is None else started
    conn = await db.connect(DB_PATH)
    try:
        state = await viewstate.build_viewstate(
            conn,
            datetime.now(UTC),
            daemon_spend_ceiling_usd=_daemon_spend_ceiling_usd(),
            daemon_spend_window=scheduler.DAEMON_SPEND_WINDOW,
            schedule=schedule,
        )
    finally:
        await conn.close()
    return HTMLResponse(render.render(state))


# The page shell: a skeleton only (7b) — the CSS/JS live in /static/board.{css,js} as plain
# files. It renders the server board and re-fetches it on each SSE tick (the projection stays
# server-side, invariant 2 — no reducer in the browser).
_SHELL = """<!doctype html>
<title>RexHunter 🦖</title>
<link rel="stylesheet" href="/static/board.css">
<div id="board"><p class="empty">loading…</p></div>
<pre id="feed"></pre>
<script src="/static/board.js"></script>
"""


@app.get("/")
async def page() -> HTMLResponse:
    """The terrarium shell: render the server-drawn board (/viewstate), then open the live SSE feed
    from the log head (?since=latest_id). Each event ticks a board re-fetch (projection stays
    server-side, invariant 2 — no reducer in the browser) and appends to the raw feed."""
    return HTMLResponse(_SHELL)
