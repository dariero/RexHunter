"""SQLite write-ahead trajectory log (ADR pillar 1).

Commit before publish (invariant 1); single writer per run (invariant 7);
events append-only and immutable. `payload` is a typed trajectory event
(see events.py) serialised to JSON; reads cross the validation boundary
(invariant 3) via read_events -> events.decode_event.
"""

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import aiosqlite

from rexhunter import events

# The write-ahead publish hook (ADR pillar 3): a committed event, offered to the broadcast hub.
# `(global_id, stored_payload_string)` — the exact JSON in the `payload` column, so a live-spliced
# viewer and a catch-up viewer render byte-identical feeds. Typed here (the lowest layer) and reused
# by the trajectory writers; the hub supplies the concrete callback. db.py never imports the hub —
# the callback is injected (inversion of control), keeping pillar 1 decoupled from pillar 3.
type PublishFn = Callable[[int, str], None]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id           TEXT PRIMARY KEY,
    territory    TEXT NOT NULL,
    started_at   TEXT NOT NULL,
    ended_at     TEXT,
    outcome      TEXT,
    abort_reason TEXT,
    -- The caps this run RAN UNDER, recorded once at start (write-once: finish_run never touches
    -- them) — input facts like territory/started_at, and the per-run HP/stamina denominators the
    -- frontend overlays onto RunView. Nullable: pre-4a rows read None.
    cost_ceiling_usd REAL,
    max_iterations   INTEGER,
    -- Whether the run's loop gives the wrap-up notice (`P5.1`), recorded once at start like the
    -- caps: 1 or 0, NULL on rows from before it.
    wrap_up          INTEGER
);

CREATE TABLE IF NOT EXISTS trajectory_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     TEXT NOT NULL REFERENCES runs(id),
    seq        INTEGER NOT NULL,
    type       TEXT NOT NULL,
    payload    TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (run_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_events_run ON trajectory_events (run_id, seq);

-- The prey pen (ADR pillar 4). `prey` is a PROJECTION (invariant 2): base fields land at
-- capture (with a PreyCapturedEvent in trajectory_events), status/decided_at/reason/provenance
-- fold from pen_events. It is not a second source of truth — it is rebuildable from the logs.
CREATE TABLE IF NOT EXISTS prey (
    id          TEXT PRIMARY KEY,                  -- uuid4; mirrored on the capture event
    run_id      TEXT NOT NULL REFERENCES runs(id), -- the hunt that caught it (provenance)
    territory   TEXT NOT NULL,
    posting     TEXT NOT NULL,
    status      TEXT NOT NULL,                     -- awaiting_verdict|feasted|released|ambered
    captured_at TEXT NOT NULL,
    decided_at  TEXT,                              -- set on a verdict, cleared on re-entry
    reason      TEXT,                              -- RELEASE: labelled rejection data
    provenance  TEXT,                              -- AMBER: why shelved
    board       TEXT,                              -- the catch reference; NULL before it
    posting_id  TEXT
);

-- The verdict log (ADR pillar 4): NOT run-scoped — a verdict arrives after the hunt has exited,
-- from a different writer (the POST handler), so it cannot be a trajectory event of the run
-- (invariant 7). Append-only; `prey.status` is its projection. Global `id` is the pen cursor.
CREATE TABLE IF NOT EXISTS pen_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    prey_id    TEXT NOT NULL REFERENCES prey(id),
    type       TEXT NOT NULL,                      -- discriminator, mirrors the payload
    payload    TEXT NOT NULL,                      -- JSON-serialised VerdictEvent
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pen_events_prey ON pen_events (prey_id, id);

-- The attention log (`P4.2`): NOT run-scoped. A human attends a territory held by a parked run
-- that closed with no click, after that run has closed and from another writer (the POST
-- handler), so it cannot be a trajectory event of the run (invariant 7). Append-only: the hold is
-- derived from it and `runs` at each read, never stored (invariant 5).
CREATE TABLE IF NOT EXISTS attention_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     TEXT NOT NULL REFERENCES runs(id),
    type       TEXT NOT NULL,                      -- discriminator, mirrors the payload
    payload    TEXT NOT NULL,                      -- JSON-serialised AttentionEvent
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attention_events_run ON attention_events (run_id);

-- Follow-up work queue (ADR pillar 4): a FEAST enqueues a draft_pitch job here, atomically with
-- the verdict. Picked up by the same background machinery as hunts; the draft (a stub this slice)
-- lands in `result` for human editing — Rex drafts, never sends (invariant 4).
CREATE TABLE IF NOT EXISTS jobs (
    id         TEXT PRIMARY KEY,
    kind       TEXT NOT NULL,                      -- 'draft_pitch'
    prey_id    TEXT NOT NULL REFERENCES prey(id),
    status     TEXT NOT NULL,                      -- queued|running|done
    result     TEXT,                               -- the stub draft, once the worker runs
    created_at TEXT NOT NULL
);
"""


def utcnow() -> str:
    # The one clock format every stored timestamp uses (runs, events, prey, pen events and
    # jobs): ISO 8601 in UTC.
    return datetime.now(UTC).isoformat()


async def drive_to_done(task: asyncio.Future[Any]) -> None:
    # A cleanup that must finish while its caller is being cancelled (a daemon shutdown, then a
    # second cancel from the task group): shield it, and wait out each re-cancel that lands on
    # this frame until it is done. A failure of the cleanup itself propagates.
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            pass


async def connect(path: str | Path) -> aiosqlite.Connection:
    # The open runs as a task of its own, so a cancel (a daemon shutdown) waits it out instead of
    # landing inside it: aiosqlite drops a connection whose open is cancelled, and its worker
    # thread later delivers the open's result to a closed event loop ("Event loop is closed",
    # tests/test_db_connect.py). The connection the open made is then closed.
    opening = asyncio.ensure_future(aiosqlite.connect(path))
    try:
        conn = await asyncio.shield(opening)
    except asyncio.CancelledError:
        await drive_to_done(asyncio.ensure_future(_close_once_open(opening)))
        raise
    try:
        await _bootstrap(conn)
    except BaseException:
        # A cancel (daemon shutdown) or an error part way through would leak the open
        # connection: its worker thread outlives the task, and aiosqlite's __del__ later stops it
        # on whatever event loop is current, a closed one in the test suite. The close survives a
        # re-cancel, which would otherwise cut it short with the worker still owing results.
        await drive_to_done(asyncio.ensure_future(conn.close()))
        raise
    return conn


async def _close_once_open(opening: asyncio.Future[aiosqlite.Connection]) -> None:
    try:
        conn = await opening
    except Exception:
        return  # the open failed, and aiosqlite stopped its worker
    await conn.close()


async def _bootstrap(conn: aiosqlite.Connection) -> None:
    await conn.execute("PRAGMA journal_mode=WAL")
    await conn.execute("PRAGMA busy_timeout=5000")
    await conn.execute("PRAGMA foreign_keys=ON")
    await conn.executescript(_SCHEMA)
    # Idempotent column-ensure for pre-4a files: CREATE TABLE IF NOT EXISTS skips an existing
    # `runs`, so a database created before the ceiling columns would die on start_run's INSERT
    # ("no such column") while every fresh-DB gate stayed green. A nullable ADD COLUMN is O(1)
    # in SQLite (no table rewrite); this fires only when a column is genuinely missing — an
    # upgrade never strands an existing log (DoD #1's spirit). The same holds for `prey` and its
    # reference columns, which capture_prey's INSERT names.
    for table, wanted in (
        (
            "runs",
            (("cost_ceiling_usd", "REAL"), ("max_iterations", "INTEGER"), ("wrap_up", "INTEGER")),
        ),
        ("prey", (("board", "TEXT"), ("posting_id", "TEXT"))),
    ):
        async with conn.execute(f"PRAGMA table_info({table})") as cursor:
            columns = {str(row[1]) for row in await cursor.fetchall()}
        for name, decl in wanted:
            if name not in columns:
                await conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    # A posting is penned once, in any status: the index decides a race between two hunts. It
    # comes after the column-ensure, so a pre-existing `prey` has the columns it names; partial,
    # so a capture from before catch by reference (board NULL) is never a duplicate.
    await conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_prey_posting ON prey (board, posting_id)"
        " WHERE board IS NOT NULL"
    )
    await conn.commit()


async def start_run(
    conn: aiosqlite.Connection,
    *,
    territory: str,
    cost_ceiling_usd: float | None = None,
    max_iterations: int | None = None,
    wrap_up: bool | None = None,
) -> str:
    """Open a run, recording the caps it runs under — write-once at start (finish_run never
    touches them; single writer, invariant 7). Recorded facts, not injected config: a ghost
    replays under the ceilings it actually ran under, whatever today's env says. `wrap_up`, the
    loop's wrap-up notice setting (`P5.1`), is recorded the same way."""
    run_id = str(uuid.uuid4())
    await conn.execute(
        "INSERT INTO runs (id, territory, started_at, cost_ceiling_usd, max_iterations, wrap_up)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (
            run_id,
            territory,
            utcnow(),
            cost_ceiling_usd,
            max_iterations,
            None if wrap_up is None else int(wrap_up),
        ),
    )
    await conn.commit()
    return run_id


async def latest_run_start(conn: aiosqlite.Connection, territory: str) -> datetime | None:
    """When the territory's newest run started, in any outcome, or None when it has no run: the
    scheduler's first deadline after a start is derived from it (`P5.1`), never stored."""
    # Every `started_at` is `utcnow()`'s ISO 8601 in UTC, so the newest is the greatest string.
    rows = await conn.execute_fetchall(
        "SELECT MAX(started_at) FROM runs WHERE territory = ?", (territory,)
    )
    ((started_at,),) = rows
    return None if started_at is None else datetime.fromisoformat(str(started_at))


# seq is assigned INSIDE the INSERT (no read-then-write gap): COALESCE(MAX(seq) + 1, 0) scoped
# to this run by `WHERE run_id = ?`. That scope is load-bearing under concurrency (invariant 7) —
# SQLite serialises the statement under the WAL write lock, so a concurrent writer on a DIFFERENT
# run never bumps this run's MAX. tests/test_invariant7.py derives the unscoped mutant by removing
# exactly that clause from this constant, proving scope is the sole variable.
APPEND_EVENT_SQL = (
    "INSERT INTO trajectory_events (run_id, seq, type, payload, created_at) "
    "SELECT ?, COALESCE(MAX(seq) + 1, 0), ?, ?, ? "
    "FROM trajectory_events WHERE run_id = ?"
)


async def append_event(
    conn: aiosqlite.Connection,
    run_id: str,
    event: events.TrajectoryEvent,
    *,
    publish: PublishFn | None = None,
) -> int:
    # The event is already typed (validated at construction) - serialising it OUT is not a
    # boundary crossing. model_dump_json() fills the payload column; event.type mirrors the
    # discriminator into the type column for SQL-side filtering.
    payload = event.model_dump_json()
    cursor = await conn.execute(
        APPEND_EVENT_SQL,
        (run_id, event.type, payload, utcnow(), run_id),
    )
    await conn.commit()
    event_id = cursor.lastrowid
    if event_id is None:  # pragma: no cover - an INSERT always sets a rowid
        raise RuntimeError("append_event: INSERT returned no rowid")
    # Write-ahead (invariant 1): publish ONLY after the commit above returns the global id. The log
    # is truth; this is the notification. A missed publish is recoverable from the log, so this
    # never blocks — the hub drops a slow viewer rather than the writer awaiting it.
    if publish is not None:
        publish(event_id, payload)
    return event_id


async def read_events(conn: aiosqlite.Connection, run_id: str) -> list[events.TrajectoryEvent]:
    """Per-run replay read, routed through the validation boundary (invariant 3).

    Every stored payload crosses events.decode_event here; a corrupt or stale row raises
    rather than leaking an untyped string into the system. Ordered by the per-run `seq`
    cursor - the ghost-replay ordering.
    """
    rows = await conn.execute_fetchall(
        "SELECT payload FROM trajectory_events WHERE run_id = ? ORDER BY seq", (run_id,)
    )
    return [events.decode_event(str(row[0])) for row in rows]


# The event types a brain call uses (W3.3-W, fragility #1): `conversation.project_messages` turns
# `tool_call`, `tool_result` and fatal `error` events into the `messages` array, and the per-run
# spend fold (`cost.fold_cost` in `loop._call_brain`) reads `usage`; a `wrap_up_notice` (`P5.1`)
# joins the user turn it follows. Every other type (thinking deltas, captures) is not
# conversation, so the brain's read never decodes it.
CONTEXT_TYPES: tuple[str, ...] = ("tool_call", "tool_result", "error", "usage", "wrap_up_notice")
_CONTEXT_SQL = (
    "SELECT payload FROM trajectory_events WHERE run_id = ?"
    f" AND type IN ({', '.join('?' for _ in CONTEXT_TYPES)}) ORDER BY seq"
)


async def read_context(conn: aiosqlite.Connection, run_id: str) -> list[events.TrajectoryEvent]:
    """The brain's read (W3.3-W): this run's events of the `CONTEXT_TYPES`, in `seq` order, each
    through the validation boundary (invariant 3). The type filter runs in SQL (the `type` column
    mirrors the discriminator, as `read_usage` relies on), so a row of any other type is never
    decoded. The model still gets the whole conversation, every turn (Darie, 17 Nov 2026): this
    narrows what is read, not what is sent. One `execute_fetchall` worker call, so no statement is
    left open if a cancel lands during the read (R2-RV1, as `read_events`)."""
    rows = await conn.execute_fetchall(_CONTEXT_SQL, (run_id, *CONTEXT_TYPES))
    return [events.decode_event(str(row[0])) for row in rows]


async def read_usage(
    conn: aiosqlite.Connection, *, since: datetime | None = None
) -> list[events.TrajectoryEvent]:
    """The id-scoped usage sub-log: EVERY run's `UsageEvent`s, ordered by the global `id` cursor
    (the SSE-stream cursor), each routed through the validation boundary (invariant 3). This is the
    read half of the daemon spend ceiling — the seq-scoped per-run read (`read_events`) folds one
    run; this folds them into a cumulative spend (inv 5, a projection of the log, not a counter).

    `since`, an aware instant, keeps the UsageEvents stored at or after it: the daemon's rolling
    window (`P5.1`). A naive one raises `ValueError`, since `astimezone` would read it as local
    time.
    """
    if since is None:
        rows = await conn.execute_fetchall(
            "SELECT payload FROM trajectory_events WHERE type = 'usage' ORDER BY id"
        )
    else:
        if since.utcoffset() is None:
            raise ValueError(f"read_usage: since must be an aware datetime, got {since!r}")
        # Compared as the stored strings: every `created_at` is `utcnow()`'s ISO 8601 in UTC, one
        # offset, its microseconds absent or six digits, so the strings order as the instants do
        # (to the microsecond, where SQLite's date functions keep three digits).
        rows = await conn.execute_fetchall(
            "SELECT payload FROM trajectory_events WHERE type = 'usage' AND created_at >= ?"
            " ORDER BY id",
            (since.astimezone(UTC).isoformat(),),
        )
    return [events.decode_event(str(row[0])) for row in rows]


async def finish_run(
    conn: aiosqlite.Connection, run_id: str, *, outcome: str, abort_reason: str | None = None
) -> None:
    await conn.execute(
        "UPDATE runs SET ended_at = ?, outcome = ?, abort_reason = ?"
        " WHERE id = ? AND outcome IS NULL",
        (utcnow(), outcome, abort_reason, run_id),
    )
    await conn.commit()


# A run is parked when its newest event, by `seq`, is its park (`P4.1`): a shutdown and the boot
# sweep tell a parked run from any other open run by this one rule.
_NEWEST_EVENT_TYPE = (
    "(SELECT type FROM trajectory_events WHERE run_id = runs.id ORDER BY seq DESC LIMIT 1)"
)


async def is_parked(conn: aiosqlite.Connection, run_id: str) -> bool:
    rows = await conn.execute_fetchall(
        f"SELECT 1 FROM runs WHERE id = ? AND {_NEWEST_EVENT_TYPE} = 'awaiting_intervention'",
        (run_id,),
    )
    return bool(rows)


class BootSweep(NamedTuple):
    parked: int  # closed at their checkpoint, needs_help
    crashed: int


async def sweep_open_runs(conn: aiosqlite.Connection) -> BootSweep:
    """Boot-time sweep: a run still open at boot did not survive its process. One that was parked
    closes at its checkpoint (`P4.1`), as needs_help, "process ended while parked"; every other is
    crashed (ADR DoD #1). Both updates commit as one transaction, the parked first.

    ended_at is backfilled from the run's last committed event - the end time is unknown, the
    last evidence is not.
    """
    parked = await conn.execute(
        f"""
        UPDATE runs
        SET outcome = 'needs_help',
            abort_reason = 'process ended while parked',
            ended_at = (SELECT MAX(created_at) FROM trajectory_events WHERE run_id = runs.id)
        WHERE outcome IS NULL AND {_NEWEST_EVENT_TYPE} = 'awaiting_intervention'
        """
    )
    crashed = await conn.execute(
        """
        UPDATE runs
        SET outcome = 'crashed',
            ended_at = (SELECT MAX(created_at) FROM trajectory_events WHERE run_id = runs.id)
        WHERE outcome IS NULL
        """
    )
    await conn.commit()
    return BootSweep(parked=parked.rowcount, crashed=crashed.rowcount)


async def mark_crashed_runs(conn: aiosqlite.Connection) -> int:
    """The boot sweep (ADR DoD #1), its count of crashed runs: `sweep_open_runs`, which closes a
    parked run at its checkpoint first."""
    return (await sweep_open_runs(conn)).crashed


# The closures that hold a territory (`P4.2`): a parked run that closed with no human click. An
# "ended at intervention" was a click, and the model's own needs_help has no reason.
UNATTENDED_REASONS: tuple[str, ...] = (
    "intervention window passed",
    "daemon shutdown while parked",
    "process ended while parked",
)


def _sql_text(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


# The hold rule (`P4.2`), over a `runs` row named `runs`: the run is its territory's newest by
# `started_at`, the order of `latest_run_start` and of the board's tile, it closed as needs_help
# for one of `UNATTENDED_REASONS`, and no attention row names it. `is_held`, `held_runs` and
# `attend` read this one fragment. Only the reasons, module constants, are written into its text;
# every caller's value is bound.
_HOLDS = (
    "runs.outcome = 'needs_help'"
    f" AND runs.abort_reason IN ({', '.join(map(_sql_text, UNATTENDED_REASONS))})"
    " AND runs.started_at ="
    " (SELECT MAX(newest.started_at) FROM runs AS newest WHERE newest.territory = runs.territory)"
    " AND NOT EXISTS"
    " (SELECT 1 FROM attention_events WHERE attention_events.run_id = runs.id)"
)


async def is_held(conn: aiosqlite.Connection, territory: str) -> bool:
    """Whether a parked run that closed with no click holds `territory` (`P4.2`): the scheduler's
    read before each launch, derived from the log at each tick (invariant 5)."""
    rows = await conn.execute_fetchall(
        f"SELECT 1 FROM runs WHERE runs.territory = ? AND {_HOLDS}", (territory,)
    )
    return bool(rows)


async def held_runs(conn: aiosqlite.Connection) -> dict[str, str]:
    """Each held territory's holding run id (`P4.2`): the board's read."""
    rows = await conn.execute_fetchall(
        f"SELECT runs.territory, runs.id FROM runs WHERE {_HOLDS} ORDER BY runs.territory, runs.id"
    )
    return {str(row[0]): str(row[1]) for row in rows}


async def attend(conn: aiosqlite.Connection, run_id: str) -> bool:
    """A human attends the run (`P4.2`). One guarded statement appends an `AttentionEvent` naming
    it only while the run holds its territory, so a second click, or a click on a run that holds
    nothing, writes nothing. True when it applied. One statement, not a read then a write: SQLite
    serialises writers, so of two clicks at once the second finds the first one's row."""
    event = events.AttentionEvent(run_id=run_id)
    cursor = await conn.execute(
        "INSERT INTO attention_events (run_id, type, payload, created_at)"
        f" SELECT runs.id, ?, ?, ? FROM runs WHERE runs.id = ? AND {_HOLDS}",
        (event.type, event.model_dump_json(), utcnow(), run_id),
    )
    await conn.commit()
    return cursor.rowcount == 1
