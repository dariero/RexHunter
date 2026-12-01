"""Production stub driver for the hunt daemon — the `P5` `brain()` placeholder.

`P2.3-wiring` needs *some* brain + registry to drive `run_scheduler` through the real
daemon lifespan. The provider-backed `brain()` is `P5` (paid); until then this stub builds
`Decision` objects directly — no model, no vendor SDK, no network, no spend. Swapping this
for `brain()` is the whole of `P5`; nothing here imports an LLM.

The lifespan reads one of two builders: `daemon_config()`, the gym's, which the lifespan gate
monkeypatches to inject a deterministic blocking tool, or `live_config(boards)`. Since `P2.4` (D9)
the daemon's default schedule is the six gym territories, hunted by the scripted keyword baseline
(`board.baseline`); `sniff`, `mock-gym` and `build_registry` stay for the recorded replays and the
wire check. Since `P5.1` `REXHUNTER_BOARDS` picks the board set (`boards_mode`): the gym by default
(`daemon_config`), or the live boards (`live_config`), which the lifespan reads from Darie's board
file (`board.live.load_live_boards`), each hunted once a day (`LIVE_INTERVAL`). Either set is
hunted by the same baseline unless `REXHUNTER_BRAIN` arms the live brain, and a daemon hunts one
set, never both.
"""

import asyncio
import os
from collections.abc import Callable, Mapping
from functools import partial
from typing import Literal

import aiosqlite

from rexhunter.board import Board
from rexhunter.board import tools as board_tools
from rexhunter.board.baseline import baseline_brain_for
from rexhunter.board.catalogue import GYM_BOARDS
from rexhunter.board.client import BoardClient
from rexhunter.decisions import (
    Brain,
    Context,
    Decision,
    HuntComplete,
    ThinkingSink,
    ToolCallDecision,
)
from rexhunter.tools import ToolRegistry
from rexhunter.verdicts import Drafter

SNIFF_INTERVAL = 5.0  # the per-sniff beat, mirroring the prototype's cadence
GYM_INTERVAL = 30.0  # each gym territory's interval (D10)
DEFAULT_SCHEDULE: dict[str, float] = dict.fromkeys(GYM_BOARDS, GYM_INTERVAL)
LIVE_INTERVAL = 24 * 3600.0  # each live territory's interval: a public board is read once a day
MAX_CONCURRENT = 4

type BoardsMode = Literal["gym", "live"]

# The board tools over the lifespan's board client: the daemon's registry is built from the client
# the lifespan owns, so neither builder builds a client itself (`/viewstate` may call
# `daemon_config` per request).
type RegistryFor = Callable[[BoardClient], ToolRegistry]


async def sniff(prey: str) -> str:
    """The one trivial, no-spend tool. Real board adapters are `P5`.

    No real board yet: a beat, then echo the scent back as the raw response the log stores
    (invariant 6). No network, no spend.
    """
    await asyncio.sleep(SNIFF_INTERVAL)
    return f"posting:{prey}"


def build_registry() -> ToolRegistry:
    """A fresh registry holding the stub tool (instantiable — no global state to leak)."""
    reg = ToolRegistry()
    reg.tool(sniff)
    return reg


def stub_brain_for(territory: str) -> Brain:
    """One sniff, then done. The scheduler re-fires each territory on its own interval.

    A FRESH brain per hunt (each owns its decision stream); exhaustion ends the hunt cleanly
    rather than starving the loop — production must not crash on an over-eager loop.
    The catch is empty: `sniff` is no posting source, so a reference to what it found would
    never resolve.
    """
    decisions: list[Decision] = [
        ToolCallDecision(tool=sniff.__name__, args={"prey": territory}),
        HuntComplete(),
    ]
    queue = iter(decisions)

    async def brain(_context: Context, _sink: ThinkingSink) -> Decision:
        # No LLM, no stream: the stub emits typed decisions directly and relays no thinking.
        try:
            return next(queue)
        except StopIteration:
            return HuntComplete()

    return brain


async def draft_pitch(conn: aiosqlite.Connection, prey_id: str) -> str:
    """The stub pitch drafter — the `P5` paid drafter's placeholder. Reads the penned posting and
    returns a draft for human editing; no LLM, no spend. Rex drafts, never sends (invariant 4)."""
    async with conn.execute("SELECT posting FROM prey WHERE id = ?", (prey_id,)) as cur:
        row = await cur.fetchone()
    posting = str(row[0]) if row is not None else prey_id
    return f"Draft pitch for {posting} — [stub, edit me]"


def gym_registry(client: BoardClient) -> ToolRegistry:
    return board_tools.build_registry(client, GYM_BOARDS)


def live_registry(boards: Mapping[str, Board], client: BoardClient) -> ToolRegistry:
    return board_tools.build_registry(client, boards)


def live_schedule(boards: Mapping[str, Board]) -> dict[str, float]:
    return dict.fromkeys(boards, LIVE_INTERVAL)


def boards_mode() -> BoardsMode:
    """The board set the daemon hunts, by `REXHUNTER_BOARDS`: `gym` when unset, or `live`. Any
    other value is a hard error: the daemon refuses to start rather than fall back to a set. In
    live mode the lifespan then reads the board file, which refuses a start with no board."""
    mode = os.environ.get("REXHUNTER_BOARDS", "gym")
    if mode == "gym":
        return "gym"
    if mode == "live":
        return "live"
    raise ValueError(f"unknown REXHUNTER_BOARDS={mode!r} (expected 'gym' or 'live')")


type Config = tuple[Mapping[str, float], Callable[[str], Brain], RegistryFor, int, Drafter]


def daemon_config() -> Config:
    """The gym's config: the builder the lifespan reads in gym mode (and the lifespan gate
    monkeypatches), and `/viewstate`'s schedule when no lifespan has stored one.

    Returns (schedule, brain_for, registry_for, max_concurrent, drafter): the scheduler's knobs,
    the registry built over the lifespan's board client, and the follow-up worker's drafter.
    `live_config` returns the same five for the live boards.
    """
    return (
        DEFAULT_SCHEDULE,
        baseline_brain_for(GYM_BOARDS),
        gym_registry,
        MAX_CONCURRENT,
        draft_pitch,
    )


def live_config(boards: Mapping[str, Board]) -> Config:
    """`daemon_config`'s live twin, over the boards the lifespan read from the board file once per
    start; `/viewstate` never calls it."""
    return (
        live_schedule(boards),
        baseline_brain_for(boards),
        partial(live_registry, boards),
        MAX_CONCURRENT,
        draft_pitch,
    )
