"""P5 Unit 3c — the thinking-on live-hunt HARNESS, proven offline before any spend.

`hunt_smoke_thinking.run_live_hunt` is the paid entrypoint. This drives its ENTIRE path — free
pre-flight → streaming hunt through the `CapturingTransport` tee → fixture write — with an injected
`httpx2.MockTransport` and a tmp fixture dir, so at spend time the ONLY untested unknown is "does
the real API accept the stream-assembled signed block". The load-bearing thing this catches that the
per-adapter tests can't: the tee passes the body through as it arrives (W3.1-K1), and we prove that
still feeds the streaming adapter (the SDK's raw mode iterates it with `iter_bytes`, framed into
lines as `iter_lines` framed them before W3.3) and the fixture write.
"""

import json
import tempfile
from pathlib import Path
from typing import Any

import httpx2
import pytest

from rexhunter import hunt_smoke_thinking, stub
from rexhunter.brain import provider, sse

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def _no_run_db_in_the_system_temp_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each harness run here passes `db_dir=tmp_path`. One that would make its run DB in the
    system temp dir, as these tests did before W3.4b (two `rexhunter-think-*` directories per
    suite run, never removed), fails instead."""
    real = tempfile.mkdtemp

    def guarded(
        suffix: str | None = None, prefix: str | None = None, dir: str | Path | None = None
    ) -> str:
        assert dir is not None, f"mkdtemp(prefix={prefix!r}) would land in the system temp dir"
        return real(suffix, prefix, dir)

    monkeypatch.setattr(tempfile, "mkdtemp", guarded)


def _sse(thinking: str, sig: str, tool_id: str, name: str, tool_input: dict[str, Any]) -> bytes:
    f: list[str] = []

    def e(event: str, data: dict[str, Any]) -> None:
        f.append(f"event: {event}\ndata: {json.dumps(data)}\n\n")

    e(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "model": "claude-sonnet-5-5",
                "content": [],
                "usage": {"input_tokens": 200, "output_tokens": 1},
            },
        },
    )
    e(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
    )
    e(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": thinking},
        },
    )
    e(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": sig},
        },
    )
    e("content_block_stop", {"type": "content_block_stop", "index": 0})
    e(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": tool_id, "name": name, "input": {}},
        },
    )
    e(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": json.dumps(tool_input)},
        },
    )
    e("content_block_stop", {"type": "content_block_stop", "index": 1})
    e(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 30},
        },
    )
    e("message_stop", {"type": "message_stop"})
    return "".join(f).encode()


CALL1 = _sse("Scouting.", "SIG-1==", "toolu_1", "sniff", {"prey": "mock-gym"})
CALL2 = _sse("Done.", "SIG-2==", "toolu_2", "hunt_complete", {"catch": []})


async def test_harness_full_path_runs_offline_and_writes_fixtures(tmp_path: Path) -> None:
    msg = {"i": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        if str(request.url) == provider.COUNT_TOKENS_URL:
            return httpx2.Response(200, json={"input_tokens": 1234})  # the free pre-flight
        i = msg["i"]
        msg["i"] += 1
        return httpx2.Response(200, content=[CALL1, CALL2][i])  # the two streaming brain calls

    summary = await hunt_smoke_thinking.run_live_hunt(
        "offline-key",
        inner=httpx2.MockTransport(handler),
        fixture_dir=tmp_path,
        db_dir=tmp_path,
    )

    # Two brain calls captured through the tee — the streaming path survives the full-body read.
    assert summary["brain_calls"] == 2
    assert summary["outcome"] == "completed"  # call two's hunt_complete ended the run cleanly
    assert summary["spend"] > 0  # usage folded from the streamed message_delta

    # Two golden fixtures written UNDER the run id, in the tmp dir (never the repo).
    fixtures = sorted((tmp_path / f"hunt_{summary['run_id']}").glob("call_*.json"))
    assert [p.read_bytes() for p in fixtures] == [CALL1, CALL2]  # the raw SSE streams, verbatim

    # And a captured fixture re-drives through the streaming assembler (it's a valid replay source).
    assembler = sse.StreamAssembler()
    for event in sse.iter_sse_events(fixtures[0].read_bytes()):
        assembler.feed(event)
    blocks = {b["type"]: b for b in assembler.assembled()["content"]}
    assert (
        blocks["thinking"]["signature"] == "SIG-1=="
    )  # signature captured verbatim off the stream


async def test_preflight_non_200_stops_before_any_paid_call(tmp_path: Path) -> None:
    """A non-200 count_tokens (auth / schema / a rejected thinking param) raises SystemExit BEFORE
    the messages endpoint is ever hit — the free call is where a bad payload surfaces, for $0."""
    hit = {"messages": 0}

    def handler(request: httpx2.Request) -> httpx2.Response:
        if str(request.url) == provider.COUNT_TOKENS_URL:
            return httpx2.Response(400, json={"error": {"message": "bad thinking param"}})
        hit["messages"] += 1
        return httpx2.Response(200, content=CALL1)

    with pytest.raises(SystemExit):
        await hunt_smoke_thinking.run_live_hunt(
            "offline-key",
            inner=httpx2.MockTransport(handler),
            fixture_dir=tmp_path,
            db_dir=tmp_path,
        )
    assert hit["messages"] == 0  # never spent — stopped at the free pre-flight


async def test_the_harness_sends_the_pinned_wire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The paid harness builds its client through the factory: every request (the pre-flight and
    # both brain calls) carries the explicit key as Bearer auth and the pinned version, never
    # x-api-key. The new wire equals the SDK defaults, so the variable below is what tells the
    # factory from a bare client: only the factory neutralises it.
    monkeypatch.setenv(
        "ANTHROPIC_CUSTOM_HEADERS", "x-api-key: sk-env\nanthropic-version: 1999-01-01"
    )
    monkeypatch.setattr(
        stub, "SNIFF_INTERVAL", 0.0
    )  # the stub sniff's 5 s beat proves nothing here
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if str(request.url) == provider.COUNT_TOKENS_URL:
            return httpx2.Response(200, json={"input_tokens": 1234})
        return httpx2.Response(200, content=[CALL1, CALL2][len(seen) - 2])

    await hunt_smoke_thinking.run_live_hunt(
        "offline-key",
        inner=httpx2.MockTransport(handler),
        fixture_dir=tmp_path,
        db_dir=tmp_path,
    )
    assert len(seen) == 3
    for request in seen:
        assert request.headers.get_list("authorization") == ["Bearer offline-key"]
        assert request.headers["anthropic-version"] == "2026-10-21"
        assert "x-api-key" not in request.headers
