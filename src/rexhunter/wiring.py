"""Which brain the daemon and the paid entrypoints run on, and the gate a paid entrypoint passes
first.

`select_brain_for` picks the stub, the caller's default brain or the live adapter by
`REXHUNTER_BRAIN`, and `paid_entry` asks for the key and the second opt-in. Composition sits here,
apart from the provider adapter, so the adapter imports no stub. Every name of the adapter's is
reached through its module (`provider.anthropic_client`, never a name imported from it), so a test
that patches one on that module patches the one used here, and no real client is built.
"""

import os
import sys
from collections.abc import Callable

import anthropic

from rexhunter.brain import adapter, conversation, presets, provider
from rexhunter.decisions import Brain
from rexhunter.tools import ToolRegistry
lazy from rexhunter import stub  # lazy: the stub path pulls in no adapter/client machinery


def paid_entry(*, before: str, paid: str) -> tuple[str, bool]:
    # The gate the three paid entrypoints share (smoke, hunt_smoke, hunt_smoke_thinking), in
    # their order: the key, or a typed exit before any client exists; then, unless
    # `--count-only` asks for the free pre-flight alone, the second opt-in, the one
    # `select_brain_for` asks the daemon for. Returns the key and whether the run is count-only.
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit(f"ANTHROPIC_API_KEY is not set — export it before {before}.")
    count_only = "--count-only" in sys.argv  # the free pre-flight only: it spends nothing
    if not count_only and os.environ.get("REXHUNTER_BRAIN") != "live":
        raise SystemExit(
            f"refusing to spend: set REXHUNTER_BRAIN=live to run the paid {paid} (opt-in only)."
        )
    return api_key, count_only


def select_brain_for(
    registry: ToolRegistry,
    *,
    default: Callable[[str], Brain] | None = None,
    system: str = presets.HUNT_SYSTEM_PROMPT,
    seed: Callable[[str], str] = conversation.seed_directive,
) -> tuple[Callable[[str], Brain], anthropic.AsyncAnthropic | None]:
    """The autonomous-spender containment (P5 Unit 2c): the daemon's `brain_for`, selected by the
    `REXHUNTER_BRAIN` env var. Default `"stub"` returns a no-spend brain and no client — a default
    start constructs nothing that could hit the network; `default` (the daemon's injectable stub
    seam, `daemon_config`'s or `live_config`'s brain) is returned when given, else the module
    `stub_brain_for`.
    `"live"` is the single opt-in that arms spending: it builds the STREAMING/THINKING adapter (`P5`
    Unit 3 — `stream=True` + adaptive thinking, so Rex's reasoning relays through the hub) over a
    real SDK client (`anthropic_client`, max_retries=0 + the pinned wire) and RETURNS that client so
    the caller (lifespan / entrypoints) owns its close. `system` and `seed` reach that adapter
    (`adapter_brain_for`'s, the sniff hunt's by default); the daemon passes the gym's (D9). The
    live brain asks for prompt caching (`prompt_cache`, `P5.1`), so the prefix each later call of
    a hunt repeats can be read from the cache at the read price.
    Any other value is a hard error, never a silent fall-through to spending.
    """
    mode = os.environ.get("REXHUNTER_BRAIN", "stub")
    if mode == "stub":
        if default is not None:
            return default, None
        return stub.stub_brain_for, None
    if mode == "live":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("REXHUNTER_BRAIN=live requires ANTHROPIC_API_KEY to be set")
        client = provider.anthropic_client(api_key, timeout=120.0)
        brain_for = adapter.adapter_brain_for(
            client=client,
            model=presets.SMOKE_MODEL,
            registry=registry,
            max_tokens=presets.HUNT_MAX_TOKENS,
            thinking=presets.HUNT_THINKING,
            stream=True,  # the daemon streams reasoning to /events — the Unit-3 brain, not 2c's
            system=system,
            seed=seed,
            prompt_cache=True,
        )
        return brain_for, client
    raise ValueError(f"unknown REXHUNTER_BRAIN={mode!r} (expected 'stub' or 'live')")
