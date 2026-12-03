"""Park-and-persist on drift (`P4.1`), the loop's half: a hunt that meets schema drift parks for a
human's click instead of aborting, and the click resumes it hot or closes it at its checkpoint.

A board body that fails the board boundary raises `DriftError`. With park on, the loop logs the
drift's fatal ErrorEvent as before, then appends `AwaitingInterventionEvent` and waits in memory,
up to its window, through a `Parking` registry; it appends `InterventionEvent` once the wait is
over. A resume goes on with the same run, whose next brain call sees the failure as the projection
already gives it. An end or the window passing closes the run as needs_help, with its reason. Park
is off unless the caller sets a window and a registry, so the wave harness and every replay score
gym-drift as before.

Offline throughout: the in-process gym, a scripted brain, and every window injected and short.
Each test waits on the run's own publish of its park, which comes after its commit, so by the time
a test runs again the run is in its wait.
"""

import asyncio
import inspect
import json
import time
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiosqlite
import httpx2
import pytest

from rexhunter import db, events
from rexhunter.board import Board
from rexhunter.board.baseline import baseline_brain_for
from rexhunter.board.catalogue import GYM_BOARDS, GYM_CATALOGUE
from rexhunter.board.client import BoardClient
from rexhunter.board.gym import GymBoard, GymPosting, HazardPlan, build_gym
from rexhunter.board.tools import build_registry, gym_seed
from rexhunter.brain import conversation
from rexhunter.decisions import (
    Brain,
    Context,
    Decision,
    HuntComplete,
    NeedsHelp,
    ThinkingSink,
    ToolCallDecision,
)
from rexhunter.errors import DriftError, FatalToolError
from rexhunter.loop import classify, run_hunt
from rexhunter.parking import Parking
from rexhunter.scheduler import run_hunts
from rexhunter.tools import ToolRegistry

pytestmark = pytest.mark.anyio

DRIFT = "gym-drift"
LIST_DRIFT = ToolCallDecision(tool="list_postings", args={"board": DRIFT})
WINDOW_S = 30.0  # a window no test waits out: each one clicks, or injects a short one
SHORT_WINDOW_S = 0.05
BOUND_S = 5.0  # every wait in this file is bounded


@asynccontextmanager
async def _registry(
    boards: dict[str, Board] = GYM_BOARDS,
    transport: httpx2.AsyncBaseTransport | None = None,
) -> AsyncGenerator[ToolRegistry]:
    gym = transport or httpx2.ASGITransport(app=build_gym(GYM_CATALOGUE))
    async with BoardClient(gym) as client:
        yield build_registry(client, boards)


def _brain(decisions: Sequence[Decision], contexts: list[Context]) -> Brain:
    # A scripted brain that keeps the context of each call it gets.
    queue = iter(decisions)

    async def scripted(context: Context, _sink: ThinkingSink) -> Decision:
        contexts.append(list(context))
        return next(queue)

    return scripted


class _Parks:
    """The run's publish hook: counts the parks it publishes. A publish comes after its commit,
    and the run starts its wait before it next yields, so a test woken by `parked` finds the run
    waiting for its click."""

    def __init__(self) -> None:
        self.count = 0
        self._changed = asyncio.Event()

    def publish(self, _event_id: int, payload: str) -> None:
        if json.loads(payload)["type"] == "awaiting_intervention":
            self.count += 1
            self._changed.set()

    async def parked(self, count: int = 1) -> None:
        async with asyncio.timeout(BOUND_S):
            while self.count < count:
                self._changed.clear()
                await self._changed.wait()


async def _run_id(conn: aiosqlite.Connection) -> str:
    ((run_id,),) = await conn.execute_fetchall("SELECT id FROM runs")
    return str(run_id)


async def _closed(conn: aiosqlite.Connection) -> list[tuple[Any, ...]]:
    rows = await conn.execute_fetchall("SELECT id, outcome, abort_reason FROM runs")
    return [tuple(row) for row in rows]


def _types(trajectory: Sequence[events.TrajectoryEvent]) -> list[str]:
    return [event.type for event in trajectory]


def _resolutions(trajectory: Sequence[events.TrajectoryEvent]) -> list[str]:
    return [e.resolution for e in trajectory if isinstance(e, events.InterventionEvent)]


async def _settle(task: asyncio.Task[Any]) -> None:
    # A test that fails while its run waits leaves no task behind: the run is cancelled, as a
    # shutdown would cancel it.
    if not task.done():
        task.cancel()
        await asyncio.wait({task}, timeout=BOUND_S)


@asynccontextmanager
async def _parked_hunt(
    conn: aiosqlite.Connection,
    registry: ToolRegistry,
    decisions: Sequence[Decision],
    contexts: list[Context],
    parks: _Parks,
    parking: Parking,
    *,
    window_s: float = WINDOW_S,
) -> AsyncGenerator[asyncio.Task[str]]:
    task = asyncio.create_task(
        run_hunt(
            conn,
            territory=DRIFT,
            brain=_brain(decisions, contexts),
            registry=registry,
            park_window_s=window_s,
            parking=parking,
            publish=parks.publish,
        )
    )
    try:
        yield task
    finally:
        await _settle(task)


DRIFT_ERROR = "FatalToolError('board body fails the boundary: missing at jobs.0.title')"


async def test_a_drifted_hunt_parks_and_a_resume_wakes_the_same_run(tmp_path: Path) -> None:
    parking, parks, contexts = Parking(), _Parks(), list[Context]()
    async with _registry() as registry:
        conn = await db.connect(tmp_path / "rex.db")
        try:
            async with _parked_hunt(
                conn, registry, [LIST_DRIFT, HuntComplete()], contexts, parks, parking
            ) as task:
                await parks.parked()
                run_id = await _run_id(conn)
                assert parking.resolve(run_id, "resume")
                assert await asyncio.wait_for(task, BOUND_S) == run_id  # the same run, woken
                assert await _closed(conn) == [(run_id, "completed", None)]  # and no other run
                trajectory = await db.read_events(conn, run_id)
        finally:
            await conn.close()

    assert _types(trajectory) == ["tool_call", "error", "awaiting_intervention", "intervention"]
    error, park = trajectory[1], trajectory[2]
    assert isinstance(error, events.ErrorEvent) and isinstance(
        park, events.AwaitingInterventionEvent
    )
    assert (error.tool, error.retryable, error.error) == ("list_postings", False, DRIFT_ERROR)
    assert (park.tool, park.window_s) == ("list_postings", WINDOW_S)
    assert park.error == "board body fails the boundary: missing at jobs.0.title"
    assert _resolutions(trajectory) == ["resume"]
    # The call after the resume reads a context that ends with the drift's fatal ErrorEvent, and
    # the projection gives the model that failure as its tool's result.
    (_, after) = contexts
    assert after[-1] == error
    messages = conversation.project_messages(DRIFT, after, registry, seed=gym_seed)
    assert messages[-1] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "", "content": DRIFT_ERROR, "is_error": True}
        ],
    }


async def test_a_parked_run_closes_when_its_window_passes(tmp_path: Path) -> None:
    parking, parks, contexts = Parking(), _Parks(), list[Context]()
    async with _registry() as registry:
        conn = await db.connect(tmp_path / "rex.db")
        try:
            async with _parked_hunt(
                conn, registry, [LIST_DRIFT], contexts, parks, parking, window_s=SHORT_WINDOW_S
            ) as task:
                run_id = await asyncio.wait_for(task, BOUND_S)
                assert not parking.resolve(run_id, "resume")  # a click after the window: nothing
                assert await _closed(conn) == [(run_id, "needs_help", "intervention window passed")]
                trajectory = await db.read_events(conn, run_id)
        finally:
            await conn.close()
    assert _types(trajectory)[-2:] == ["awaiting_intervention", "intervention"]
    assert _resolutions(trajectory) == ["window_passed"]
    assert len(contexts) == 1  # no brain call after the park


async def test_an_end_click_closes_the_parked_run(tmp_path: Path) -> None:
    parking, parks, contexts = Parking(), _Parks(), list[Context]()
    async with _registry() as registry:
        conn = await db.connect(tmp_path / "rex.db")
        try:
            async with _parked_hunt(conn, registry, [LIST_DRIFT], contexts, parks, parking) as task:
                await parks.parked()
                run_id = await _run_id(conn)
                assert parking.resolve(run_id, "end")
                await asyncio.wait_for(task, BOUND_S)
                assert await _closed(conn) == [(run_id, "needs_help", "ended at intervention")]
                trajectory = await db.read_events(conn, run_id)
        finally:
            await conn.close()
    assert _resolutions(trajectory) == ["end"]
    assert len(contexts) == 1


async def test_a_second_drift_after_a_resume_parks_again(tmp_path: Path) -> None:
    parking, parks, contexts = Parking(), _Parks(), list[Context]()
    async with _registry() as registry:
        conn = await db.connect(tmp_path / "rex.db")
        try:
            async with _parked_hunt(
                conn, registry, [LIST_DRIFT, LIST_DRIFT], contexts, parks, parking
            ) as task:
                await parks.parked(1)
                run_id = await _run_id(conn)
                assert parking.resolve(run_id, "resume")
                await parks.parked(2)
                assert parking.resolve(run_id, "end")
                await asyncio.wait_for(task, BOUND_S)
                assert await _closed(conn) == [(run_id, "needs_help", "ended at intervention")]
                trajectory = await db.read_events(conn, run_id)
        finally:
            await conn.close()
    assert _types(trajectory) == 2 * [
        "tool_call",
        "error",
        "awaiting_intervention",
        "intervention",
    ]
    assert _resolutions(trajectory) == ["resume", "end"]


async def test_the_park_is_committed_before_it_is_published(tmp_path: Path) -> None:
    # Write-ahead (invariant 1): when the run publishes its park, another connection already
    # reads it from the log; and by the time the test runs again, the run waits for its click.
    db_path = tmp_path / "rex.db"
    parking, contexts = Parking(), list[Context]()
    seen: list[list[str]] = []
    parked = asyncio.Event()

    def publish(event_id: int, payload: str) -> None:
        if json.loads(payload)["type"] != "awaiting_intervention":
            return
        import sqlite3

        reader = sqlite3.connect(db_path)
        try:
            rows = reader.execute(
                "SELECT type FROM trajectory_events WHERE id = ?", (event_id,)
            ).fetchall()
        finally:
            reader.close()
        seen.append([str(row[0]) for row in rows])
        parked.set()

    async with _registry() as registry:
        conn = await db.connect(db_path)
        try:
            task = asyncio.create_task(
                run_hunt(
                    conn,
                    territory=DRIFT,
                    brain=_brain([LIST_DRIFT, NeedsHelp()], contexts),
                    registry=registry,
                    park_window_s=WINDOW_S,
                    parking=parking,
                    publish=publish,
                )
            )
            try:
                await asyncio.wait_for(parked.wait(), BOUND_S)
                assert parking.resolve(await _run_id(conn), "resume")  # it is waiting already
                await asyncio.wait_for(task, BOUND_S)
            finally:
                await _settle(task)
        finally:
            await conn.close()
    assert seen == [["awaiting_intervention"]]


async def test_a_click_as_the_window_closes_is_kept() -> None:
    # A click and the window's end fall due in one turn of the event loop, the click first: the
    # click was told it applied, and the wait keeps it, though `wait_for` reports a timeout.
    parking = Parking()
    loop = asyncio.get_running_loop()
    waiting = asyncio.create_task(parking.wait("run-1", 0.2))
    try:
        await asyncio.sleep(0)  # the wait has begun; its window ends 0.2 s from here
        applied: list[bool] = []
        loop.call_at(loop.time() + 0.01, lambda: applied.append(parking.resolve("run-1", "end")))
        # Hold the loop past both, so they run in one turn, the click first.
        time.sleep(0.3)  # noqa: ASYNC251 - the block is the point
        assert await asyncio.wait_for(waiting, BOUND_S) == "end"
        assert applied == [True]
    finally:
        await _settle(waiting)


async def test_a_second_click_before_the_run_wakes_applies_nothing() -> None:
    # Two clicks before the run wakes: the first fills the Future, and the second finds it done
    # though the registry still holds it, so only the first applies.
    parking = Parking()
    waiting = asyncio.create_task(parking.wait("run-1", WINDOW_S))
    try:
        await asyncio.sleep(0)  # the wait has begun
        assert parking.resolve("run-1", "end")
        assert not parking.resolve("run-1", "resume")
        assert await asyncio.wait_for(waiting, BOUND_S) == "end"
    finally:
        await _settle(waiting)


async def test_park_is_off_by_default(tmp_path: Path) -> None:
    # The wave harness and every replay set no window: gym-drift ends at its fatal tool failure,
    # with no park, as the eval expects.
    assert inspect.signature(run_hunt).parameters["park_window_s"].default is None
    assert inspect.signature(run_hunt).parameters["parking"].default is None
    async with _registry() as registry:
        run_ids = await asyncio.wait_for(
            run_hunts(
                tmp_path / "rex.db",
                [DRIFT],
                brain_for=baseline_brain_for(GYM_BOARDS),
                registry=registry,
                max_concurrent=1,
            ),
            BOUND_S,
        )
    conn = await db.connect(tmp_path / "rex.db")
    try:
        (run_id,) = run_ids
        assert run_id is not None
        assert await _closed(conn) == [(run_id, "aborted", "tool failure")]
        assert _types(await db.read_events(conn, run_id)) == ["tool_call", "error"]
    finally:
        await conn.close()


async def test_a_park_window_needs_a_registry(tmp_path: Path) -> None:
    conn = await db.connect(tmp_path / "rex.db")
    try:
        async with _registry() as registry:
            for window_s, parking in ((WINDOW_S, None), (None, Parking())):
                with pytest.raises(ValueError, match="set together"):
                    await run_hunt(
                        conn,
                        territory=DRIFT,
                        brain=_brain([], []),
                        registry=registry,
                        park_window_s=window_s,
                        parking=parking,
                    )
        assert await _closed(conn) == []  # refused before the run opened
    finally:
        await conn.close()


def test_a_drift_is_a_fatal_tool_error_that_reads_as_one() -> None:
    drift = DriftError("board body fails the boundary: missing at jobs.0.title", raw_response=b"{}")
    assert isinstance(drift, FatalToolError)
    assert classify(drift) is False  # fatal: never retried
    assert repr(drift) == DRIFT_ERROR  # the text an ErrorEvent stored before `P4.1`
    assert drift.raw_response == b"{}"


_UTF8 = "park-utf8"
_CAFE = GymPosting(
    posting_id="5001",
    title="AI Engineer, Café Search",
    location="Montréal",
    team="Applied AI",
    description=("Build and evaluate agents.",),
    planted="prey",
)


def _invalid_utf8() -> tuple[dict[str, Board], httpx2.AsyncBaseTransport]:
    board = GymBoard(ats="greenhouse", postings=(_CAFE,), plan=HazardPlan(encoding="invalid_utf8"))
    boards = {
        _UTF8: Board(name=_UTF8, ats="greenhouse", token="parkco", base_url="http://gym/greenhouse")
    }
    return boards, httpx2.ASGITransport(app=build_gym({"parkco": board}))


def _gym() -> tuple[dict[str, Board], httpx2.AsyncBaseTransport]:
    return GYM_BOARDS, httpx2.ASGITransport(app=build_gym(GYM_CATALOGUE))


def _another_posting() -> tuple[dict[str, Board], httpx2.AsyncBaseTransport]:
    # A board that answers posting 7 to a read of any other: a body that passes the boundary.
    other = {"id": 7, "title": "AI Engineer", "location": {"name": "Sydney"}}
    body = json.dumps(other | {"absolute_url": "http://gym/x", "content": ""}).encode()
    return GYM_BOARDS, httpx2.MockTransport(lambda _request: httpx2.Response(200, content=body))


@pytest.mark.parametrize(
    ("territory", "decision", "board", "error"),
    [
        (
            _UTF8,
            ToolCallDecision(tool="list_postings", args={"board": _UTF8}),
            _invalid_utf8,
            "FatalToolError('board body is not valid UTF-8')",
        ),
        (
            DRIFT,
            ToolCallDecision(tool="list_postings", args={"board": "gym-nowhere"}),
            _gym,
            "FatalToolError(\"unknown board: 'gym-nowhere'\")",
        ),
        (
            "gym-greenhouse",
            ToolCallDecision(
                tool="read_posting", args={"board": "gym-greenhouse", "posting_id": "4001001"}
            ),
            _another_posting,
            "FatalToolError(\"board answered posting '7'\")",
        ),
    ],
    ids=["invalid-utf8", "unknown-board", "wrong-posting-id"],
)
async def test_only_drift_parks(
    territory: str,
    decision: ToolCallDecision,
    board: Callable[[], tuple[dict[str, Board], httpx2.AsyncBaseTransport]],
    error: str,
    tmp_path: Path,
) -> None:
    # Each of the other fatal board failures aborts as before, with park on.
    parking, parks, contexts = Parking(), _Parks(), list[Context]()
    boards, transport = board()
    async with _registry(boards, transport) as registry:
        conn = await db.connect(tmp_path / "rex.db")
        try:
            run_id = await asyncio.wait_for(
                run_hunt(
                    conn,
                    territory=territory,
                    brain=_brain([decision], contexts),
                    registry=registry,
                    park_window_s=WINDOW_S,
                    parking=parking,
                    publish=parks.publish,
                ),
                BOUND_S,
            )
            assert await _closed(conn) == [(run_id, "aborted", "tool failure")]
            trajectory = await db.read_events(conn, run_id)
        finally:
            await conn.close()
    assert parks.count == 0
    assert _types(trajectory) == ["tool_call", "error"]
    assert [e.error for e in trajectory if isinstance(e, events.ErrorEvent)] == [error]
