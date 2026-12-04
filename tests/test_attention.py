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
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import aiosqlite
import httpx2
import pydantic
import pytest

from rexhunter import db, events
from rexhunter.board.catalogue import GYM_BOARDS, GYM_CATALOGUE
from rexhunter.board.client import BoardClient
from rexhunter.board.gym import build_gym
from rexhunter.board.tools import build_registry
from rexhunter.decisions import (
    Brain,
    Context,
    Decision,
    ThinkingSink,
    ToolCallDecision,
)
from rexhunter.loop import run_hunt
from rexhunter.parking import Parking
from rexhunter.tools import ToolRegistry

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
