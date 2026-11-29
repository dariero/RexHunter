"""Park-and-persist's hot path (ADR pillar 4, `P4.1`): the in-memory registry of parked runs.

A hunt that meets schema drift records its park in the log, then waits here for a human's click, up
to its window. The registry holds one Future per waiting run, in this process only: a click fills
it, and a click for a run that is not waiting here, or whose wait is over, applies nothing. The log
stays the truth: a click lost with its process is an accepted limit, and the run then closes at its
checkpoint on the next boot.
"""

import asyncio
from typing import Literal

type Choice = Literal["resume", "end"]
type Resolution = Literal["resume", "end", "window_passed"]

# The daemon's window, in seconds; the `PARK_WINDOW_S` variable overrides it.
PARK_WINDOW_S = 120.0


class Parking:
    """The runs of this process that wait for a click, by run id. The daemon's lifespan makes one
    and hands it to the scheduler's hunts and to `POST /intervention`."""

    def __init__(self) -> None:
        self._waiting: dict[str, asyncio.Future[Choice]] = {}

    def resolve(self, run_id: str, choice: Choice) -> bool:
        """Give the waiting run a human's choice. True only when the run waits here and its Future
        is not done, so a second click, a click for a run that is not parked here and a click after
        its wait is over each apply nothing."""
        future = self._waiting.get(run_id)
        if future is None or future.done():
            return False
        future.set_result(choice)
        return True

    async def wait(self, run_id: str, window_s: float) -> Resolution:
        """Wait for a click on the run, `window_s` seconds at most. The window is the one timer:
        when it passes, `wait_for` cancels the Future, so a click after it finds the Future done."""
        future: asyncio.Future[Choice] = asyncio.get_running_loop().create_future()
        self._waiting[run_id] = future
        try:
            return await asyncio.wait_for(future, timeout=window_s)
        except TimeoutError:
            # A click that filled the Future as the window closed was told it applied: keep it.
            if future.done() and not future.cancelled():
                return future.result()
            return "window_passed"
        finally:
            del self._waiting[run_id]
