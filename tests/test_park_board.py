"""Park-and-persist on drift (`P4.1`), the board's half: a parked run's card shows Resume, End and
its deadline, and its territory's tile waits.

The fold derives a run's open park from its two events (invariant 2): an `AwaitingInterventionEvent`
opens it, and the `InterventionEvent` after it closes it. The deadline is the park event's own
time plus its window, folded from the log and never read from a clock (invariant 5), so the live
board and a ghost replay of the run draw the same card. `render` stays pure: it reads no clock,
and any ticking countdown is board.js's.
"""

import ast
import inspect
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from rexhunter import db, events, render, view, viewstate
from rexhunter.view import LogRow, ParkView

pytestmark = pytest.mark.anyio

NOON = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)  # DAY
PARKED_AT = "2026-11-29T09:00:00+00:00"
CALL = events.ToolCallEvent(tool="list_postings", raw_request=b'{"board":"gym-drift"}')
ERROR = events.ErrorEvent(tool="list_postings", retryable=False, error="drift", raw_request=b"")
PARK = events.AwaitingInterventionEvent(
    tool="list_postings",
    error="board body fails the boundary: missing at jobs.0.title",
    window_s=120.0,
)


def _rows(*trail: events.TrajectoryEvent, run_id: str = "run-a") -> list[LogRow]:
    return [
        LogRow(id=n + 1, seq=n, run_id=run_id, created_at=PARKED_AT, event=event)
        for n, event in enumerate(trail)
    ]


def test_a_parked_run_card_shows_resume_end_and_its_deadline() -> None:
    state = view.project(_rows(CALL, ERROR, PARK), NOON)
    (run,) = state.runs
    assert run.park == ParkView(
        tool="list_postings",
        error="board body fails the boundary: missing at jobs.0.title",
        until="2026-11-29T09:02:00+00:00",  # the park's time plus its 120 s
    )
    html = render.render(state)
    assert '<article class="run" data-rex="parked">' in html
    assert '<button data-run-id="run-a" data-choice="resume">Resume</button>' in html
    assert '<button data-run-id="run-a" data-choice="end">End</button>' in html
    assert '<time datetime="2026-11-29T09:02:00+00:00">' in html
    assert "board body fails the boundary: missing at jobs.0.title" in html


@pytest.mark.parametrize("resolution", ["resume", "end", "window_passed"])
def test_a_resolved_park_leaves_no_open_park(resolution: str) -> None:
    resolved = events.InterventionEvent.model_validate({"resolution": resolution})
    state = view.project(_rows(CALL, ERROR, PARK, resolved), NOON)
    (run,) = state.runs
    assert run.park is None
    html = render.render(state)
    assert "data-choice" not in html
    assert 'data-rex="parked"' not in html


def test_a_second_park_opens_again_after_a_resume() -> None:
    resume = events.InterventionEvent(resolution="resume")
    (run,) = view.project(_rows(CALL, ERROR, PARK, resume, CALL, ERROR, PARK), NOON).runs
    assert run.park is not None


def test_a_park_with_no_instant_keeps_the_fold_total() -> None:
    # A hand-edited log whose time does not parse: the card keeps its buttons, with no deadline.
    rows = [row._replace(created_at="not a time") for row in _rows(CALL, ERROR, PARK)]
    (run,) = view.project(rows, NOON).runs
    assert run.park is not None and run.park.until is None
    html = render.render(view.project(rows, NOON))
    assert 'data-choice="resume"' in html and "<time" not in html


def test_the_deadline_is_folded_not_read_from_a_clock() -> None:
    # Two clocks, both in the day: the same park, the same card. The clock only sets day or night.
    later = datetime(2026, 11, 29, 17, 59, tzinfo=UTC)
    assert view.project(_rows(CALL, ERROR, PARK), NOON).runs == (
        view.project(_rows(CALL, ERROR, PARK), later).runs
    )
    # render takes the state alone and imports no clock: html, and the view's types.
    assert list(inspect.signature(render.render).parameters) == ["state"]
    tree = ast.parse(Path(render.__file__).read_text())
    imported = {
        alias.name if isinstance(node, ast.Import) else str(node.module)
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    }
    assert imported == {"html", "rexhunter.view"}


async def _seed_parked(db_path: Path, *, closed: bool = False) -> str:
    conn = await db.connect(db_path)
    try:
        run_id = await db.start_run(conn, territory="gym-drift")
        for event in (CALL, ERROR, PARK):
            await db.append_event(conn, run_id, event)
        if closed:
            resolved = events.InterventionEvent(resolution="window_passed")
            await db.append_event(conn, run_id, resolved)
            await db.finish_run(
                conn, run_id, outcome="needs_help", abort_reason="intervention window passed"
            )
    finally:
        await conn.close()
    return run_id


_TILE = re.compile(r'<article class="tile" data-tile="([^"]+)"><span class="territory">([^<]+)<')


async def _tiles(db_path: Path) -> dict[str, str]:
    # Each tile's drawn state, by territory, from the board as the browser gets it.
    conn = await db.connect(db_path)
    try:
        state = await viewstate.build_viewstate(conn, NOON, schedule=("gym-drift", "gym-lever"))
    finally:
        await conn.close()
    return {territory: tile for tile, territory in _TILE.findall(render.render(state))}


async def test_the_tile_waits_while_its_run_is_parked(tmp_path: Path) -> None:
    await _seed_parked(tmp_path / "parked.db")
    assert await _tiles(tmp_path / "parked.db") == {
        "gym-drift": "waiting",
        "gym-lever": "dormant",
    }
    # Once the park closes the run without a resume, the tile is cracked earth, as needs_help is.
    await _seed_parked(tmp_path / "closed.db", closed=True)
    assert (await _tiles(tmp_path / "closed.db"))["gym-drift"] == "cracked-earth"


@pytest.mark.parametrize("reason", ["daemon shutdown while parked", "process ended while parked"])
async def test_a_run_closed_at_its_checkpoint_draws_no_park(reason: str, tmp_path: Path) -> None:
    # A shutdown or a boot closes a parked run with no InterventionEvent, so the fold keeps its
    # park open; the board still draws no choice for it, since it draws cards for live runs only
    # and a tile waits only for an open run.
    conn = await db.connect(tmp_path / "rex.db")
    try:
        run_id = await db.start_run(conn, territory="gym-drift")
        for event in (CALL, ERROR, PARK):
            await db.append_event(conn, run_id, event)
        await db.finish_run(conn, run_id, outcome="needs_help", abort_reason=reason)
        state = await viewstate.build_viewstate(conn, NOON, schedule=("gym-drift",))
    finally:
        await conn.close()
    (run,) = state.runs
    assert run.park is not None  # the fold alone leaves it open
    (tile,) = state.territories
    assert (tile.latest_outcome, tile.waiting) == ("needs_help", False)
    html = render.render(state)
    assert "data-choice" not in html
    assert 'data-rex="parked"' not in html
    assert _TILE.findall(html) == [("cracked-earth", "gym-drift")]


async def test_an_open_run_with_no_park_still_hunts(tmp_path: Path) -> None:
    conn = await db.connect(tmp_path / "rex.db")
    try:
        run_id = await db.start_run(conn, territory="gym-drift")
        await db.append_event(conn, run_id, CALL)
    finally:
        await conn.close()
    assert (await _tiles(tmp_path / "rex.db"))["gym-drift"] == "hunting"


async def test_a_ghost_replay_of_a_parked_run_draws_the_live_card(tmp_path: Path) -> None:
    # One reducer, two cursors (invariant 2): the run's seq cursor folds the rows the live id
    # cursor folds, and the deadline comes from those rows, so the two boards are one board.
    run_id = await _seed_parked(tmp_path / "rex.db")
    conn = await db.connect(tmp_path / "rex.db")
    try:
        live = await viewstate.build_viewstate(conn, NOON, schedule=("gym-drift",))
        ghost = await viewstate.build_viewstate(conn, NOON, run_id=run_id, schedule=("gym-drift",))
    finally:
        await conn.close()
    (card,) = live.runs
    assert card.park is not None and card.park.until is not None
    assert ghost.runs == live.runs
    assert render.render(ghost) == render.render(live)


def test_the_board_posts_a_click_to_the_intervention_endpoint() -> None:
    script = (Path(render.__file__).parent / "static" / "board.js").read_text()
    assert "closest('button[data-choice]')" in script
    assert "fetch('/intervention'" in script
    assert "run_id: pick.dataset.runId, choice: pick.dataset.choice" in script
