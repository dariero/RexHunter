"""db.connect under a cancel: the cause of the intermittent aiosqlite warning (W3.4b).

The warning ("Event loop is closed" from an aiosqlite worker thread, a
PytestUnhandledThreadExceptionWarning that surfaced in tests/test_stage5_gate.py) came from a
connection db.connect opened and never closed: a daemon shutdown that cancelled a task while it
was still inside db.connect left the connection's worker thread running, and aiosqlite's
`__del__` later stopped it on whatever event loop was current, by then a closed one. Bisected to
test_stage4_gate.py::test_boot_crash_sweep_marks_the_run_but_leaves_prey_untouched, whose short
body shuts the daemon down while its job worker may still be connecting.

A cancel can also land earlier, while aiosqlite.connect itself still opens the connection:
aiosqlite then drops the connection, and its worker thread delivers the open's result to the closed
loop. db.connect now waits such an open out and closes what it made, and pyproject's filterwarnings
turns either leak into a failed test.
"""

import asyncio
import sqlite3
import threading
import warnings
from pathlib import Path
from typing import Any

import aiosqlite
import pytest

from rexhunter import db

pytestmark = pytest.mark.anyio

_SQLITE_CONNECT = sqlite3.connect


def _workers() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if "_connection_worker_thread" in t.name}


async def test_a_cancel_inside_connect_closes_the_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = asyncio.Event()

    async def held(self: aiosqlite.Connection, sql_script: str) -> aiosqlite.Cursor:
        # The schema bootstrap never finishes: the cancel lands after the connection opened.
        entered.set()
        await asyncio.Event().wait()
        raise AssertionError(f"unreachable: {self!r} {sql_script[:20]!r}")

    before = _workers()
    monkeypatch.setattr(aiosqlite.Connection, "executescript", held)
    task = asyncio.create_task(db.connect(tmp_path / "rex.db"))
    await entered.wait()
    opened = _workers() - before
    assert len(opened) == 1  # the connection db.connect opened, held inside its bootstrap
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    for thread in opened:
        thread.join(timeout=1.0)
    assert [t.name for t in opened if t.is_alive()] == []  # and it was closed, its thread done


class _Gate:
    """Holds the connection's worker thread before its n-th call into sqlite3, the open being call
    0, so a cancel lands while the event loop still waits for that call's result."""

    def __init__(self, at: int) -> None:
        self.at = at
        self.calls = 0
        self.reached = threading.Event()
        self.release = threading.Event()
        self.worker: threading.Thread | None = None

    def passing(self) -> None:
        call, self.calls = self.calls, self.calls + 1
        if call == self.at:
            self.worker = threading.current_thread()
            self.reached.set()
            self.release.wait(timeout=10.0)


class _Held:
    # The sqlite3 connection aiosqlite drives, each of its calls passing the gate first, on the
    # worker thread that makes the call.
    def __init__(self, conn: sqlite3.Connection, gate: _Gate) -> None:
        self._conn = conn
        self._gate = gate

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._conn, name)
        if not callable(attr):
            return attr

        def held(*args: Any, **kwargs: Any) -> Any:
            self._gate.passing()
            return attr(*args, **kwargs)

        return held


def _hold(monkeypatch: pytest.MonkeyPatch, gate: _Gate) -> None:
    def connect(*args: Any, **kwargs: Any) -> Any:
        gate.passing()
        return _Held(_SQLITE_CONNECT(*args, **kwargs), gate)

    monkeypatch.setattr(sqlite3, "connect", connect)


def _calls_to_open(path: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    gate = _Gate(at=-1)
    _hold(monkeypatch, gate)

    async def open_and_close() -> int:
        conn = await db.connect(path)
        calls = gate.calls
        await conn.close()
        return calls

    return asyncio.run(open_and_close())


async def _cancel_at_the_gate(path: Path, gate: _Gate, cancels: int) -> None:
    task = asyncio.create_task(db.connect(path))
    for _ in range(5000):  # bounded, so a worker that never reaches the gate fails, never hangs
        if gate.reached.is_set():
            break
        await asyncio.sleep(0.001)
    else:
        raise AssertionError(f"the worker never reached call {gate.at}")
    for _ in range(cancels):
        task.cancel()
        for _ in range(10):  # the cancel runs on as far as it can while the worker is held
            await asyncio.sleep(0)
        if task.done():
            break
    if not task.done():
        gate.release.set()  # db.connect waits for the held call: the worker goes on
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize("cancels", [1, 3], ids=["one-cancel", "three-cancels"])
def test_a_cancel_at_any_call_of_connect_leaves_no_worker_behind(
    cancels: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A worker thread still owed a result when its event loop closes delivers it to the closed
    # loop and raises "Event loop is closed"; pyproject's filterwarnings fails the test on it. One
    # cancel at the open is enough for that; three reach past aiosqlite's own close at any call.
    calls = _calls_to_open(tmp_path / "count.db", monkeypatch)
    assert calls > 1  # the open and the bootstrap's calls
    for at in range(calls):
        gate = _Gate(at)
        _hold(monkeypatch, gate)
        asyncio.run(_cancel_at_the_gate(tmp_path / f"rex-{at}.db", gate, cancels))
        gate.release.set()  # the loop is closed: a worker still held goes on now
        assert gate.worker is not None
        gate.worker.join(timeout=5.0)
        assert not gate.worker.is_alive()


@pytest.mark.parametrize(
    "warning",
    [pytest.PytestUnhandledThreadExceptionWarning, pytest.PytestUnraisableExceptionWarning],
)
def test_a_thread_or_unraisable_exception_fails_its_test(warning: type[Warning]) -> None:
    # pytest reports either one as this warning; pyproject's filterwarnings makes it an error.
    with pytest.raises(warning):
        warnings.warn(warning("a worker thread raised"), stacklevel=1)
