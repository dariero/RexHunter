"""The attention record (`P4.2`): a parked run that closes with no human click holds its territory,
and the daemon's scheduler starts no run there until a human attends.

A run holds its territory when it is the territory's newest run by `started_at`, it closed as
needs_help for one of three reasons, "intervention window passed", "daemon shutdown while parked"
or "process ended while parked", and no row of `attention_events` names it. "Ended at
intervention" was a human's click, and the model's own needs_help, completed, aborted and crashed
hold nothing. The hold is derived from the log at each tick (invariant 5), so it survives a
restart, and only the daemon's scheduler reads it: the wave harness never holds. `POST /attend
{run_id}` is the human's act, one guarded append to a log that is not run-scoped, so it writes no
trajectory event and no `runs` row (invariant 7). The board draws Attend on a held tile, which
stays cracked earth.

Offline throughout: the in-process gym, scripted brains, and the scheduler's clock and sleep
injected. Every wait is bounded.
"""

import asyncio
import inspect
import json
import logging
import re
import sqlite3
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import aiosqlite
import httpx2
import pydantic
import pytest

from rexhunter import db, events, render, server, viewstate
from rexhunter.board.catalogue import GYM_BOARDS, GYM_CATALOGUE
from rexhunter.board.client import BoardClient
from rexhunter.board.gym import build_gym
from rexhunter.board.tools import build_registry
from rexhunter.decisions import (
    Brain,
    Context,
    Decision,
    HuntComplete,
    ThinkingSink,
    ToolCallDecision,
)
from rexhunter.hub import Hub
from rexhunter.loop import run_hunt
from rexhunter.parking import Parking
from rexhunter.scheduler import run_hunts, run_scheduler
from rexhunter.tools import ToolRegistry
from rexhunter.view import Phase, TerritoryView, ViewState

pytestmark = pytest.mark.anyio

DRIFT = "gym-drift"
OTHER = "gym-lever"
LIST_DRIFT = ToolCallDecision(tool="list_postings", args={"board": DRIFT})
# The scheduler's clock. Every run a test plants is stamped before it, and every run a hunt starts
# is stamped later, by the wall clock, so the newest run is the one a test expects.
NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
HOUR = 3600.0
BOUND_S = 5.0
WINDOW_PASSED = "intervention window passed"

type Close = Callable[[aiosqlite.Connection], Awaitable[None]]


@contextmanager
def _stamped(at: datetime) -> Generator[None]:
    # Every row written inside is stamped `at`, through the log's one clock (`db.utcnow`).
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(db, "utcnow", lambda: at.isoformat())
        yield


async def _plant(
    db_path: Path,
    territory: str,
    outcome: str | None,
    reason: str | None,
    *,
    at: datetime = NOW - timedelta(hours=2),
) -> str:
    """A run of `territory` started `at` and closed with `outcome` and `reason`; open on None."""
    with _stamped(at):
        conn = await db.connect(db_path)
        try:
            run_id = await db.start_run(conn, territory=territory)
            if outcome is not None:
                await db.finish_run(conn, run_id, outcome=outcome, abort_reason=reason)
        finally:
            await conn.close()
    return run_id


async def _rows(db_path: Path, table: str) -> list[tuple[Any, ...]]:
    conn = await db.connect(db_path)
    try:
        rows = await conn.execute_fetchall(f"SELECT * FROM {table} ORDER BY rowid")
    finally:
        await conn.close()
    return [tuple(row) for row in rows]


def _scripted(*decisions: Decision) -> Brain:
    queue = iter(decisions)

    async def brain(_context: Context, _sink: ThinkingSink) -> Decision:
        return next(queue)

    return brain


@asynccontextmanager
async def _gym() -> AsyncGenerator[ToolRegistry]:
    async with BoardClient(httpx2.ASGITransport(app=build_gym(GYM_CATALOGUE))) as client:
        yield build_registry(client, GYM_BOARDS)


# The three closures of a park with no click, each by its own path (`P4.1`).


async def _window_passes(conn: aiosqlite.Connection) -> None:
    async with _gym() as registry:
        hunt = run_hunt(
            conn,
            territory=DRIFT,
            brain=_scripted(LIST_DRIFT),
            registry=registry,
            park_window_s=0.05,
            parking=Parking(),
        )
        await asyncio.wait_for(hunt, BOUND_S)


async def _shutdown_while_parked(conn: aiosqlite.Connection) -> None:
    parked = asyncio.Event()

    def publish(_event_id: int, payload: str) -> None:
        if json.loads(payload)["type"] == "awaiting_intervention":
            parked.set()

    async with _gym() as registry:
        hunt = asyncio.create_task(
            run_hunt(
                conn,
                territory=DRIFT,
                brain=_scripted(LIST_DRIFT),
                registry=registry,
                park_window_s=30.0,
                parking=Parking(),
                publish=publish,
            )
        )
        try:
            await asyncio.wait_for(parked.wait(), BOUND_S)
        finally:
            hunt.cancel()
            await asyncio.wait({hunt}, timeout=BOUND_S)


async def _process_ends_while_parked(conn: aiosqlite.Connection) -> None:
    run_id = await db.start_run(conn, territory=DRIFT)
    park = events.AwaitingInterventionEvent(tool="list_postings", error="drift", window_s=120.0)
    await db.append_event(conn, run_id, park)
    await db.sweep_open_runs(conn)


@pytest.mark.parametrize(
    ("close", "reason"),
    [
        (_window_passes, "intervention window passed"),
        (_shutdown_while_parked, "daemon shutdown while parked"),
        (_process_ends_while_parked, "process ended while parked"),
    ],
    ids=["window", "shutdown", "boot"],
)
async def test_a_park_that_closed_with_no_click_holds_its_territory(
    close: Close, reason: str, tmp_path: Path
) -> None:
    conn = await db.connect(tmp_path / "rex.db")
    try:
        await close(conn)
        ((run_id, outcome, abort_reason),) = await conn.execute_fetchall(
            "SELECT id, outcome, abort_reason FROM runs"
        )
        assert (outcome, abort_reason) == ("needs_help", reason)
        assert await db.is_held(conn, DRIFT)
        assert not await db.is_held(conn, OTHER)  # the hold is its own territory's
        assert await db.held_runs(conn) == {DRIFT: str(run_id)}
    finally:
        await conn.close()


@pytest.mark.parametrize(
    ("outcome", "reason"),
    [
        ("needs_help", "ended at intervention"),  # a human's click
        ("needs_help", None),  # the model's own
        ("completed", None),
        ("aborted", "tool failure"),
        ("aborted", "daemon shutdown"),
        ("crashed", None),
        (None, None),  # still open
        ("aborted", WINDOW_PASSED),  # no path writes it: the rule asks needs_help too
    ],
    ids=[
        "ended",
        "model-needs-help",
        "completed",
        "tool-failure",
        "shutdown",
        "crashed",
        "open",
        "aborted-unattended",
    ],
)
async def test_no_other_closure_holds(
    outcome: str | None, reason: str | None, tmp_path: Path
) -> None:
    db_path = tmp_path / "rex.db"
    run_id = await _plant(db_path, DRIFT, outcome, reason)
    conn = await db.connect(db_path)
    try:
        assert not await db.is_held(conn, DRIFT)
        assert await db.held_runs(conn) == {}
        assert not await db.attend(conn, run_id)
    finally:
        await conn.close()
    assert await _rows(db_path, "attention_events") == []


async def test_only_the_territorys_newest_run_holds(tmp_path: Path) -> None:
    db_path = tmp_path / "rex.db"
    # gym-drift: a held closure, then a newer completed run, then a newer open one.
    await _plant(db_path, DRIFT, "needs_help", WINDOW_PASSED, at=NOW - timedelta(hours=4))
    await _plant(db_path, DRIFT, "completed", None, at=NOW - timedelta(hours=3))
    await _plant(db_path, DRIFT, "needs_help", WINDOW_PASSED, at=NOW - timedelta(hours=2))
    await _plant(db_path, DRIFT, None, None, at=NOW - timedelta(hours=1))
    # gym-lever: a completed run, then a newer held closure.
    await _plant(db_path, OTHER, "completed", None, at=NOW - timedelta(hours=4))
    held = await _plant(db_path, OTHER, "needs_help", WINDOW_PASSED, at=NOW - timedelta(hours=3))
    conn = await db.connect(db_path)
    try:
        assert not await db.is_held(conn, DRIFT)
        assert await db.is_held(conn, OTHER)
        assert await db.held_runs(conn) == {OTHER: held}
    finally:
        await conn.close()


async def test_a_click_on_a_run_that_holds_nothing_writes_nothing(tmp_path: Path) -> None:
    db_path = tmp_path / "rex.db"
    superseded = await _plant(
        db_path, OTHER, "needs_help", WINDOW_PASSED, at=NOW - timedelta(hours=3)
    )
    completed = await _plant(db_path, OTHER, "completed", None, at=NOW - timedelta(hours=2))
    held = await _plant(db_path, DRIFT, "needs_help", WINDOW_PASSED)
    conn = await db.connect(db_path)
    try:
        for run_id in (superseded, completed, "no-such-run", ""):
            assert not await db.attend(conn, run_id)
        assert await _rows(db_path, "attention_events") == []
        assert await db.attend(conn, held)
        assert not await db.attend(conn, held)  # attended already
    finally:
        await conn.close()
    assert [row[1] for row in await _rows(db_path, "attention_events")] == [held]


async def test_two_clicks_at_once_write_one_row(tmp_path: Path) -> None:
    # Two connections, as two POSTs have: SQLite serialises the two writes, and the second finds
    # the first one's row.
    db_path = tmp_path / "rex.db"
    held = await _plant(db_path, DRIFT, "needs_help", WINDOW_PASSED)
    first, second = await db.connect(db_path), await db.connect(db_path)
    try:
        applied = await asyncio.gather(db.attend(first, held), db.attend(second, held))
    finally:
        await first.close()
        await second.close()
    assert sorted(applied) == [False, True]
    assert len(await _rows(db_path, "attention_events")) == 1


def test_an_attention_is_no_trajectory_event() -> None:
    payload = events.AttentionEvent(run_id="run-a").model_dump_json()
    assert json.loads(payload) == {"type": "attention", "run_id": "run-a"}
    with pytest.raises(pydantic.ValidationError):
        events.decode_event(payload)


async def _runs(db_path: Path) -> list[tuple[Any, ...]]:
    conn = await db.connect(db_path)
    try:
        rows = await conn.execute_fetchall(
            "SELECT id, outcome, abort_reason FROM runs ORDER BY started_at"
        )
    finally:
        await conn.close()
    return [tuple(row) for row in rows]


async def _log(db_path: Path) -> dict[str, list[tuple[Any, ...]]]:
    # Every row of every table, so a test can show that a step wrote nothing.
    conn = await db.connect(db_path)
    try:
        tables = await conn.execute_fetchall(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    finally:
        await conn.close()
    return {str(name): await _rows(db_path, str(name)) for (name,) in tables}


def _done(_territory: str) -> Brain:
    return _scripted(HuntComplete())


class _Ticks:
    """The scheduler's injected sleep: each call is recorded, then waits until the test lets it
    go, so a test reads the log between two ticks of a territory."""

    def __init__(self) -> None:
        self.delays: list[float] = []
        self._go: list[asyncio.Event] = []
        self._changed = asyncio.Event()

    async def sleep(self, delay: float) -> None:
        go = asyncio.Event()
        self.delays.append(delay)
        self._go.append(go)
        self._changed.set()
        await go.wait()

    async def asked(self, count: int) -> None:
        async with asyncio.timeout(BOUND_S):
            while len(self.delays) < count:
                self._changed.clear()
                await self._changed.wait()

    def release(self, index: int) -> None:
        self._go[index].set()


@asynccontextmanager
async def _scheduler(
    db_path: Path, ticks: _Ticks, *, ceiling: float | None = None
) -> AsyncGenerator[None]:
    # The daemon's scheduler over one territory, its clock at NOW and its sleep the test's.
    task = asyncio.create_task(
        run_scheduler(
            db_path,
            {DRIFT: HOUR},
            brain_for=_done,
            registry=ToolRegistry(),
            max_concurrent=1,
            daemon_spend_ceiling_usd=ceiling,
            now=lambda: NOW,
            sleep=ticks.sleep,
        )
    )
    try:
        yield
    finally:
        task.cancel()
        await asyncio.wait({task}, timeout=BOUND_S)


async def test_attend_releases_the_hold_once_and_the_next_tick_hunts(tmp_path: Path) -> None:
    db_path = tmp_path / "rex.db"
    held = await _plant(db_path, DRIFT, "needs_help", WINDOW_PASSED)
    ticks = _Ticks()
    async with _scheduler(db_path, ticks):
        await ticks.asked(1)  # the first tick found the territory held, and slept its interval
        assert await _runs(db_path) == [(held, "needs_help", WINDOW_PASSED)]
        conn = await db.connect(db_path)
        try:
            assert await db.attend(conn, held)
            assert not await db.attend(conn, held)  # once
            assert not await db.is_held(conn, DRIFT)
        finally:
            await conn.close()
        ticks.release(0)  # the next tick
        await ticks.asked(2)
        runs = await _runs(db_path)
    assert ticks.delays == [HOUR, HOUR]  # no wake in between: the release waits for the tick
    assert runs[0] == (held, "needs_help", WINDOW_PASSED)
    assert [row[1:] for row in runs[1:]] == [("completed", None)]


async def test_the_hold_survives_a_restart(tmp_path: Path) -> None:
    # Two starts of the scheduler on the same log: each derives the hold from it.
    db_path = tmp_path / "rex.db"
    held = await _plant(db_path, DRIFT, "needs_help", WINDOW_PASSED)
    for _ in range(2):
        ticks = _Ticks()
        async with _scheduler(db_path, ticks):
            await ticks.asked(1)
        assert ticks.delays == [HOUR]
        assert await _runs(db_path) == [(held, "needs_help", WINDOW_PASSED)]


async def test_a_held_tick_logs_one_line_and_writes_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The hold is read before the spend gate: with a ceiling of 0 the gate would refuse too, and
    # log its own line.
    db_path = tmp_path / "rex.db"
    await _plant(db_path, DRIFT, "needs_help", WINDOW_PASSED)
    before = await _log(db_path)
    caplog.set_level(logging.INFO, logger="rexhunter")
    ticks = _Ticks()
    async with _scheduler(db_path, ticks, ceiling=0.0):
        await ticks.asked(1)
        lines = [record.getMessage() for record in caplog.records if record.name == "rexhunter"]
    assert lines == ["'gym-drift' is held until a human attends its parked run; no hunt"]
    assert await _log(db_path) == before


async def test_the_wave_harness_never_holds(tmp_path: Path) -> None:
    db_path = tmp_path / "rex.db"
    held = await _plant(db_path, DRIFT, "needs_help", WINDOW_PASSED)
    run_ids = await asyncio.wait_for(
        run_hunts(db_path, [DRIFT], brain_for=_done, registry=ToolRegistry(), max_concurrent=1),
        BOUND_S,
    )
    (run_id,) = run_ids
    assert await _runs(db_path) == [
        (held, "needs_help", WINDOW_PASSED),
        (run_id, "completed", None),
    ]
    # Neither the wave harness nor a single hunt takes a hold setting.
    assert "hold" not in inspect.signature(run_hunts).parameters
    assert "hold" not in inspect.signature(run_hunt).parameters


class _Hub(Hub):
    """The app's hub, keeping each notification with the count of attention rows another
    connection read when it came, so a test sees that the POST notifies after its commit."""

    def __init__(self, db_path: Path) -> None:
        super().__init__()
        self._db_path = db_path
        self.notified: list[tuple[str, int]] = []

    def notify(self, payload: str) -> None:
        reader = sqlite3.connect(self._db_path)
        try:
            ((count,),) = reader.execute("SELECT COUNT(*) FROM attention_events").fetchall()
        finally:
            reader.close()
        self.notified.append((payload, int(count)))
        super().notify(payload)


@asynccontextmanager
async def _app(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[tuple[httpx2.AsyncClient, _Hub]]:
    # The real app over ASGI, with no lifespan: the hub stands in for the lifespan's.
    hub = _Hub(db_path)
    monkeypatch.setattr(server, "DB_PATH", str(db_path))
    monkeypatch.setattr(server.app.state, "hub", hub, raising=False)
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=server.app), base_url="http://rex"
    ) as client:
        yield client, hub


async def test_the_attend_post_is_guarded_and_notifies_once_after_its_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "rex.db"
    conn = await db.connect(db_path)
    try:
        await _window_passes(conn)  # a held run, with its trajectory in the log
        ((held,),) = await conn.execute_fetchall("SELECT id FROM runs")
    finally:
        await conn.close()
    completed = await _plant(db_path, OTHER, "completed", None)
    runs, trajectory = await _rows(db_path, "runs"), await _rows(db_path, "trajectory_events")
    async with _app(db_path, monkeypatch) as (client, hub):
        nothing = await client.post("/attend", json={"run_id": completed})
        first = await client.post("/attend", json={"run_id": held})
        second = await client.post("/attend", json={"run_id": held})
    assert (nothing.status_code, nothing.json()) == (200, {"applied": False})
    assert (first.status_code, first.json()) == (200, {"applied": True})
    assert (second.status_code, second.json()) == (200, {"applied": False})
    attention = events.AttentionEvent(run_id=str(held))
    assert hub.notified == [(attention.model_dump_json(), 1)]  # once, after the commit
    # The attention log alone is written (invariant 7).
    assert await _rows(db_path, "runs") == runs
    assert await _rows(db_path, "trajectory_events") == trajectory
    ((_, run_id, kind, payload, _),) = await _rows(db_path, "attention_events")
    assert (run_id, kind) == (held, "attention")
    assert events.AttentionEvent.model_validate_json(payload) == attention


@pytest.mark.parametrize(
    "body", [{}, {"run": "x"}, {"run_id": 7}, {"run_id": None}], ids=["empty", "key", "int", "null"]
)
async def test_an_attend_body_with_no_run_id_is_refused(
    body: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "rex.db"
    await _plant(db_path, DRIFT, "needs_help", WINDOW_PASSED)
    before = await _log(db_path)
    async with _app(db_path, monkeypatch) as (client, hub):
        response = await client.post("/attend", json=body)
    assert response.status_code == 422  # the boundary refuses it (invariant 3)
    assert hub.notified == []
    assert await _log(db_path) == before


_TILE = re.compile(
    r'<article class="tile" data-tile="([^"]+)"><span class="territory">([^<]+)</span>'
    r"(.*?)</article>"
)


async def _tiles(db_path: Path) -> dict[str, tuple[str, str]]:
    # Each tile's drawn state and what follows its name, by territory, as the browser gets it.
    conn = await db.connect(db_path)
    try:
        state = await viewstate.build_viewstate(conn, NOW, schedule=(DRIFT, OTHER))
    finally:
        await conn.close()
    return {
        territory: (tile, rest) for tile, territory, rest in _TILE.findall(render.render(state))
    }


async def test_a_held_tile_shows_attend_until_the_click(tmp_path: Path) -> None:
    db_path = tmp_path / "rex.db"
    held = await _plant(db_path, DRIFT, "needs_help", WINDOW_PASSED)
    await _plant(db_path, OTHER, "needs_help", "ended at intervention")  # cracked earth, no hold
    assert await _tiles(db_path) == {
        DRIFT: ("cracked-earth", f'<button data-attend="{held}">Attend</button>'),
        OTHER: ("cracked-earth", ""),
    }
    conn = await db.connect(db_path)
    try:
        assert await db.attend(conn, held)
    finally:
        await conn.close()
    assert await _tiles(db_path) == {DRIFT: ("cracked-earth", ""), OTHER: ("cracked-earth", "")}


def test_the_held_run_id_crosses_the_escape() -> None:
    tile = TerritoryView(
        territory=DRIFT, latest_outcome="needs_help", last_started_at="t", held_run='r"<&>'
    )
    state = ViewState(
        high_water=0, runs=(), pen=(), spent_usd=0.0, phase=Phase.DAY, territories=(tile,)
    )
    assert '<button data-attend="r&quot;&lt;&amp;&gt;">Attend</button>' in render.render(state)


def test_the_board_posts_an_attend_click() -> None:
    script = (Path(render.__file__).parent / "static" / "board.js").read_text()
    assert "closest('button[data-attend]')" in script
    assert "fetch('/attend'" in script
    assert "run_id: attend.dataset.attend" in script
