"""Park-and-persist on drift (`P4.1`), the daemon's half: the intervention POST, and a parked run
closed at its checkpoint by a shutdown and by the next boot.

The lifespan makes one `Parking` registry, hands it to the scheduler's hunts with the window
`PARK_WINDOW_S` gives (120 s unset), and `POST /intervention` fills a parked run's Future through
it. The POST appends nothing: the run's own task records the click (invariant 7). A shutdown that
lands while a run is parked closes it as needs_help, "daemon shutdown while parked"; a boot that
finds a run whose newest event is its park closes it as needs_help, "process ended while parked",
and every other open run as crashed, as before (DoD #1).

Offline throughout: the in-process gym and the stub daemon's keyword baseline. No test waits out
the daemon's 120 s: each clicks, or shuts the daemon down.
"""

import asyncio
import json
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiosqlite
import httpx2
import pytest

from rexhunter import db, events, server
from rexhunter.board.catalogue import GYM_BOARDS, GYM_CATALOGUE
from rexhunter.board.client import BoardClient
from rexhunter.board.gym import build_gym
from rexhunter.board.tools import build_registry
from rexhunter.decisions import Brain, Context, Decision, ThinkingSink, ToolCallDecision
from rexhunter.loop import run_hunt
from rexhunter.parking import Parking
from rexhunter.tools import ToolRegistry

pytestmark = pytest.mark.anyio

DRIFT = "gym-drift"
LIST_DRIFT = ToolCallDecision(tool="list_postings", args={"board": DRIFT})
WINDOW_S = 30.0
BOUND_S = 5.0


@asynccontextmanager
async def _registry() -> AsyncGenerator[ToolRegistry]:
    async with BoardClient(httpx2.ASGITransport(app=build_gym(GYM_CATALOGUE))) as client:
        yield build_registry(client, GYM_BOARDS)


def _brain(decisions: Sequence[Decision]) -> Brain:
    queue = iter(decisions)

    async def scripted(_context: Context, _sink: ThinkingSink) -> Decision:
        return next(queue)

    return scripted


async def _settle(task: asyncio.Task[Any]) -> None:
    # A test that fails while its run waits leaves no task behind: the run is cancelled, as a
    # shutdown would cancel it.
    if not task.done():
        task.cancel()
        await asyncio.wait({task}, timeout=BOUND_S)


def _on_park(parked: asyncio.Event) -> db.PublishFn:
    # The run publishes its park after the commit and starts its wait before it next yields.
    def publish(_event_id: int, payload: str) -> None:
        if json.loads(payload)["type"] == "awaiting_intervention":
            parked.set()

    return publish


@asynccontextmanager
async def _app(parking: Parking | None = None) -> AsyncGenerator[httpx2.AsyncClient]:
    # The real app over ASGI; `parking`, when given, stands in for the lifespan's registry.
    if parking is not None:
        server.app.state.parking = parking
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=server.app), base_url="http://rex"
    ) as client:
        yield client


async def _click(client: httpx2.AsyncClient, run_id: str, choice: str) -> Any:
    response = await client.post("/intervention", json={"run_id": run_id, "choice": choice})
    return response.status_code, response.json()


async def _trajectory_rows(conn: aiosqlite.Connection) -> int:
    ((count,),) = await conn.execute_fetchall("SELECT COUNT(*) FROM trajectory_events")
    return int(count)


async def _runs(conn: aiosqlite.Connection, territory: str) -> list[tuple[Any, ...]]:
    rows = await conn.execute_fetchall(
        "SELECT id, outcome, abort_reason FROM runs WHERE territory = ? ORDER BY started_at",
        (territory,),
    )
    return [tuple(row) for row in rows]


async def _poll(db_path: Path, sql: str, done: int) -> None:
    # Bounded, so the suite never hangs on a daemon that never parks.
    conn = await db.connect(db_path)
    try:
        for _ in range(500):
            ((count,),) = await conn.execute_fetchall(sql)
            if int(count) >= done:
                return
            await asyncio.sleep(0.01)
    finally:
        await conn.close()
    raise AssertionError(f"never reached {done}: {sql}")


def _resolutions(trajectory: Sequence[events.TrajectoryEvent]) -> list[str]:
    return [e.resolution for e in trajectory if isinstance(e, events.InterventionEvent)]


@pytest.fixture(autouse=True)
def _state(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each test's registry on app.state is undone with it.
    monkeypatch.setattr(server.app.state, "parking", None, raising=False)


async def test_a_click_that_finds_no_parked_run_applies_nothing(tmp_path: Path) -> None:
    parking, parked = Parking(), asyncio.Event()
    async with _registry() as registry, _app(parking) as client:
        conn = await db.connect(tmp_path / "rex.db")
        try:
            assert await _click(client, "no-such-run", "resume") == (200, {"applied": False})
            hunt = asyncio.create_task(
                run_hunt(
                    conn,
                    territory=DRIFT,
                    brain=_brain([LIST_DRIFT]),
                    registry=registry,
                    park_window_s=WINDOW_S,
                    parking=parking,
                    publish=_on_park(parked),
                )
            )
            try:
                await asyncio.wait_for(parked.wait(), BOUND_S)
                ((run_id, _, _),) = await _runs(conn, DRIFT)
                before = await _trajectory_rows(conn)
                # A choice outside the two fails the boundary (invariant 3) and applies nothing.
                assert (await _click(client, run_id, "apply"))[0] == 422
                assert await _trajectory_rows(conn) == before
                assert await _click(client, run_id, "end") == (200, {"applied": True})
                second = await _click(client, run_id, "resume")
                assert second == (200, {"applied": False})
                await asyncio.wait_for(hunt, BOUND_S)
                closed = await _trajectory_rows(conn)
                after = await _click(client, run_id, "resume")
                assert after == (200, {"applied": False})
                assert await _trajectory_rows(conn) == closed
            finally:
                await _settle(hunt)
            assert await _runs(conn, DRIFT) == [(run_id, "needs_help", "ended at intervention")]
            trajectory = await db.read_events(conn, run_id)
        finally:
            await conn.close()
    assert _resolutions(trajectory) == ["end"]  # one click recorded, by the run itself


async def test_the_intervention_post_appends_no_trajectory_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A run waits with no log at all: the POST fills its Future and opens no connection, so it
    # cannot append to any trajectory (invariant 7).
    db_path = tmp_path / "rex.db"
    monkeypatch.setattr(server, "DB_PATH", str(db_path))
    parking = Parking()
    waiting = asyncio.create_task(parking.wait("run-1", WINDOW_S))
    try:
        await asyncio.sleep(0)  # the wait has begun
        async with _app(parking) as client:
            assert await _click(client, "run-1", "resume") == (200, {"applied": True})
        assert await asyncio.wait_for(waiting, BOUND_S) == "resume"
    finally:
        await _settle(waiting)
    assert not db_path.exists()


async def test_a_shutdown_while_parked_closes_at_the_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A cancel that lands while the run is parked closes it at its checkpoint, and a second cancel
    # during that write does not stop it; the cancel then propagates.
    parking, parked = Parking(), asyncio.Event()
    cleanup_started, release_cleanup = asyncio.Event(), asyncio.Event()
    real_finish = db.finish_run

    async def gated_finish(
        conn: aiosqlite.Connection, run_id: str, *, outcome: str, abort_reason: str | None = None
    ) -> None:
        cleanup_started.set()
        await release_cleanup.wait()  # the window for the second cancel
        await real_finish(conn, run_id, outcome=outcome, abort_reason=abort_reason)

    monkeypatch.setattr(db, "finish_run", gated_finish)
    async with _registry() as registry:
        conn = await db.connect(tmp_path / "rex.db")
        try:
            hunt = asyncio.create_task(
                run_hunt(
                    conn,
                    territory=DRIFT,
                    brain=_brain([LIST_DRIFT]),
                    registry=registry,
                    park_window_s=WINDOW_S,
                    parking=parking,
                    publish=_on_park(parked),
                )
            )
            try:
                await asyncio.wait_for(parked.wait(), BOUND_S)
                hunt.cancel()  # the daemon's shutdown
                await asyncio.wait_for(cleanup_started.wait(), BOUND_S)
                hunt.cancel()  # a second cancel, during the closing write
                release_cleanup.set()
                await asyncio.wait({hunt}, timeout=BOUND_S)
                assert hunt.cancelled()  # the cancel propagated
            finally:
                release_cleanup.set()
                await _settle(hunt)
            ((run_id, *closed),) = await _runs(conn, DRIFT)
            trajectory = await db.read_events(conn, run_id)
        finally:
            await conn.close()
    assert closed == ["needs_help", "daemon shutdown while parked"]
    assert trajectory[-1].type == "awaiting_intervention"  # no InterventionEvent on this path
    assert _resolutions(trajectory) == []
    assert not parking.resolve(run_id, "resume")  # its wait is over


async def test_the_boot_sweep_closes_a_parked_run_at_its_checkpoint(tmp_path: Path) -> None:
    error = events.ErrorEvent(tool="list_postings", retryable=False, error="drift", raw_request=b"")
    park = events.AwaitingInterventionEvent(tool="list_postings", error="drift", window_s=120.0)
    resume = events.InterventionEvent(resolution="resume")
    call = events.ToolCallEvent(tool="list_postings", raw_request=b"{}")
    conn = await db.connect(tmp_path / "rex.db")
    try:
        trails = {
            "parked": [call, error, park],
            "open": [call],
            "resumed": [call, error, park, resume, call],
            "closed": [call, error, park],
        }
        run_ids: dict[str, str] = {}
        for name, trail in trails.items():
            run_ids[name] = await db.start_run(conn, territory=name)
            for event in trail:
                await db.append_event(conn, run_ids[name], event)
        await db.finish_run(conn, run_ids["closed"], outcome="needs_help", abort_reason="x")
        ((parked_at,),) = await conn.execute_fetchall(
            "SELECT MAX(created_at) FROM trajectory_events WHERE run_id = ?", (run_ids["parked"],)
        )

        assert await db.sweep_open_runs(conn) == db.BootSweep(parked=1, crashed=2)
        rows = await conn.execute_fetchall(
            "SELECT territory, outcome, abort_reason, ended_at FROM runs ORDER BY territory"
        )
        assert await db.sweep_open_runs(conn) == db.BootSweep(parked=0, crashed=0)  # a no-op
    finally:
        await conn.close()
    closed = {str(row[0]): tuple(row[1:3]) for row in rows}
    assert closed == {
        "parked": ("needs_help", "process ended while parked"),  # not crashed
        "open": ("crashed", None),  # as before (DoD #1)
        "resumed": ("crashed", None),  # its newest event is no park
        "closed": ("needs_help", "x"),  # untouched
    }
    assert {str(row[0]): row[3] for row in rows}["parked"] == parked_at


async def _no_scheduler(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    handed: list[dict[str, Any]] = []
    started = asyncio.Event()

    async def scheduler_spy(*_args: Any, **kwargs: Any) -> None:
        handed.append(kwargs)
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "run_scheduler", scheduler_spy)
    return handed


async def test_the_daemon_boot_closes_a_parked_run_at_its_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "rex.db"
    monkeypatch.setattr(server, "DB_PATH", str(db_path))
    seed = await db.connect(db_path)
    try:
        parked = await db.start_run(seed, territory=DRIFT)
        park = events.AwaitingInterventionEvent(tool="list_postings", error="drift", window_s=1.0)
        await db.append_event(seed, parked, park)
        crashed = await db.start_run(seed, territory="gym-lever")
    finally:
        await seed.close()
    await _no_scheduler(monkeypatch)
    async with server.app.router.lifespan_context(server.app):
        pass
    conn = await db.connect(db_path)
    try:
        assert await _runs(conn, DRIFT) == [(parked, "needs_help", "process ended while parked")]
        assert await _runs(conn, "gym-lever") == [(crashed, "crashed", None)]
    finally:
        await conn.close()


@pytest.mark.parametrize(("value", "window_s"), [(None, 120.0), ("7.5", 7.5)])
async def test_the_daemon_parks_with_its_window_and_its_registry(
    value: str | None, window_s: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is None:
        monkeypatch.delenv("PARK_WINDOW_S", raising=False)
    else:
        monkeypatch.setenv("PARK_WINDOW_S", value)
    monkeypatch.setattr(server, "DB_PATH", str(tmp_path / "rex.db"))
    handed = await _no_scheduler(monkeypatch)
    async with server.app.router.lifespan_context(server.app):
        for _ in range(500):
            if handed:
                break
            await asyncio.sleep(0.01)
        ((kwargs),) = handed
        assert kwargs["park_window_s"] == window_s
        assert isinstance(kwargs["parking"], Parking)
        assert kwargs["parking"] is server.app.state.parking  # the POST's registry


async def test_the_daemon_closes_its_parked_run_at_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stub daemon hunts gym-drift with the keyword baseline: its list drifts, and the run
    # parks for the daemon's window; the shutdown closes it at that checkpoint.
    db_path = tmp_path / "rex.db"
    monkeypatch.delenv("REXHUNTER_BRAIN", raising=False)
    monkeypatch.delenv("PARK_WINDOW_S", raising=False)
    monkeypatch.setattr(server, "DB_PATH", str(db_path))
    async with server.app.router.lifespan_context(server.app):
        await _poll(
            db_path,
            "SELECT COUNT(*) FROM trajectory_events WHERE type = 'awaiting_intervention'",
            1,
        )
    conn = await db.connect(db_path)
    try:
        ((run_id, *closed),) = await _runs(conn, DRIFT)
        trajectory = await db.read_events(conn, run_id)
    finally:
        await conn.close()
    assert closed == ["needs_help", "daemon shutdown while parked"]
    park = trajectory[-1]
    assert isinstance(park, events.AwaitingInterventionEvent)
    assert park.window_s == 120.0


async def test_a_click_on_the_daemon_resumes_its_parked_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Through the lifespan's own registry: a resume wakes gym-drift's run, whose baseline lists
    # the board again and meets the same drift, so the same run parks again (expected: the
    # baseline lists page 1 whenever its context holds no list result).
    db_path = tmp_path / "rex.db"
    monkeypatch.delenv("REXHUNTER_BRAIN", raising=False)
    monkeypatch.setattr(server, "DB_PATH", str(db_path))
    parks = "SELECT COUNT(*) FROM trajectory_events WHERE type = 'awaiting_intervention'"
    async with server.app.router.lifespan_context(server.app):
        await _poll(db_path, parks, 1)
        conn = await db.connect(db_path)
        try:
            ((run_id, _, _),) = await _runs(conn, DRIFT)
        finally:
            await conn.close()
        async with _app() as client:
            assert await _click(client, run_id, "resume") == (200, {"applied": True})
        await _poll(db_path, parks, 2)
    conn = await db.connect(db_path)
    try:
        assert await _runs(conn, DRIFT) == [(run_id, "needs_help", "daemon shutdown while parked")]
        trajectory = await db.read_events(conn, run_id)
    finally:
        await conn.close()
    assert [e.type for e in trajectory] == [
        "tool_call",
        "error",
        "awaiting_intervention",
        "intervention",
        "tool_call",
        "error",
        "awaiting_intervention",
    ]
    assert _resolutions(trajectory) == ["resume"]
