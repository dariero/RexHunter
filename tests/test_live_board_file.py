"""The live board file (`P5.1d`): the repo holds no board list. A live daemon reads its boards from
the local JSON file `REXHUNTER_LIVE_BOARDS` names, once per start, through one strict model.

An entry names its territory, its ATS shape, its board token or Lever site, and for Lever an
optional region. It names no host, so every loaded board is https on an allowlisted host of its own
shape. Each refusal comes before the log is opened and shows none of the file's text. Every board
here is invented and every file is a test's own, under its `tmp_path`; the lifespan tests replace
the scheduler, so nothing is hunted and nothing reaches a network.
"""

import asyncio
import importlib
import json
import pkgutil
import traceback
from collections.abc import Collection, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import rexhunter
from rexhunter import server
from rexhunter.board import Board, live
from rexhunter.board.catalogue import GYM_BOARDS

pytestmark = pytest.mark.anyio

VARIABLE = "REXHUNTER_LIVE_BOARDS"
ATS_HOSTS = {
    "greenhouse": frozenset({"boards-api.greenhouse.io"}),
    "lever": frozenset({"api.lever.co", "api.eu.lever.co"}),
}
ACME = {"name": "acme", "ats": "lever", "token": "acme"}
# A token-shaped value that a refusal must never show.
HIDDEN = "sk-board-7f3a9c21e5"


def _file(tmp_path: Path, content: object, name: str = "boards.json") -> Path:
    path = tmp_path / name
    path.write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode())
    return path


def _named(monkeypatch: pytest.MonkeyPatch, path: Path | str) -> None:
    monkeypatch.setenv(VARIABLE, str(path))


def _refusal(monkeypatch: pytest.MonkeyPatch, path: Path) -> RuntimeError:
    _named(monkeypatch, path)
    with pytest.raises(RuntimeError) as caught:
        live.load_live_boards()
    return caught.value


@pytest.mark.parametrize("spelling", ["absolute", "home"])
def test_live_boards_load_from_the_named_file(
    spelling: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _file(
        tmp_path,
        {
            "boards": [
                {"name": "quokka-careers", "ats": "greenhouse", "token": "QuokkaCo_2"},
                {"name": "acme", "ats": "lever", "token": "acme"},
                {"name": "euco", "ats": "lever", "token": "eu-co", "region": "eu"},
                {"name": "bilby", "ats": "greenhouse", "token": "bilby", "region": "global"},
                {"name": "9-lives", "ats": "lever", "token": "9lives", "region": "global"},
            ]
        },
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    _named(monkeypatch, path if spelling == "absolute" else "~/boards.json")
    boards = live.load_live_boards()
    gh, lv, eu = (
        "https://boards-api.greenhouse.io",
        "https://api.lever.co",
        "https://api.eu.lever.co",
    )
    assert boards == {
        "quokka-careers": Board("quokka-careers", "greenhouse", "QuokkaCo_2", gh),
        "acme": Board("acme", "lever", "acme", lv),
        "euco": Board("euco", "lever", "eu-co", eu),
        "bilby": Board("bilby", "greenhouse", "bilby", gh),
        "9-lives": Board("9-lives", "lever", "9lives", lv),
    }
    assert list(boards) == ["quokka-careers", "acme", "euco", "bilby", "9-lives"]  # file order
    for board in boards.values():
        host = board.base_url.removeprefix("https://")
        assert board.base_url == f"https://{host}"  # bare: no path, port, query or userinfo
        assert host in live.LIVE_HOSTS and host in ATS_HOSTS[board.ats]


# Each case: the file's content, and the first error's type and location the refusal names.
REFUSED: list[tuple[str, object, str]] = [
    ("not JSON", b"boards: acme", "json_invalid at the file"),
    (
        "not UTF-8",
        b'{"boards": [{"name": "acme\xff", "ats": "lever"}]}',
        "json_invalid at the file",
    ),
    ("not an object", [ACME], "model_type at the file"),
    ("no boards", {}, "missing at boards"),
    ("an empty list", {"boards": []}, "too_short at boards"),
    ("an unknown field", {"boards": [ACME], "hosts": ["a.example"]}, "extra_forbidden at <key>"),
    (
        "a base_url",
        {"boards": [{**ACME, "base_url": "https://a.example"}]},
        "extra_forbidden at boards.0.<key>",
    ),
    ("a host", {"boards": [{**ACME, "host": "a.example"}]}, "extra_forbidden at boards.0.<key>"),
    (
        "a url",
        {"boards": [{**ACME, "url": "https://a.example"}]},
        "extra_forbidden at boards.0.<key>",
    ),
    ("an unknown ats", {"boards": [{**ACME, "ats": "workday"}]}, "literal_error at boards.0.ats"),
    ("no token", {"boards": [{"name": "acme", "ats": "lever"}]}, "missing at boards.0.token"),
    ("a number token", {"boards": [{**ACME, "token": 7}]}, "string_type at boards.0.token"),
    (
        "an empty token",
        {"boards": [{**ACME, "token": ""}]},
        "string_pattern_mismatch at boards.0.token",
    ),
    (
        "a path token",
        {"boards": [{**ACME, "token": "acme/jobs"}]},
        "string_pattern_mismatch at boards.0.token",
    ),
    (
        "a dotted token",
        {"boards": [{**ACME, "token": "acme.io"}]},
        "string_pattern_mismatch at boards.0.token",
    ),
    (
        "a long token",
        {"boards": [{**ACME, "token": "a" * 101}]},
        "string_pattern_mismatch at boards.0.token",
    ),
    (
        "a token and newline",
        {"boards": [{**ACME, "token": "acme\n"}]},
        "string_pattern_mismatch at boards.0.token",
    ),
    (
        "a capital name",
        {"boards": [{**ACME, "name": "Acme"}]},
        "string_pattern_mismatch at boards.0.name",
    ),
    (
        "a hyphen first",
        {"boards": [{**ACME, "name": "-acme"}]},
        "string_pattern_mismatch at boards.0.name",
    ),
    (
        "an underscore name",
        {"boards": [{**ACME, "name": "acme_co"}]},
        "string_pattern_mismatch at boards.0.name",
    ),
    (
        "a long name",
        {"boards": [{**ACME, "name": "a" * 64}]},
        "string_pattern_mismatch at boards.0.name",
    ),
    (
        "a name and newline",
        {"boards": [{**ACME, "name": "acme\n"}]},
        "string_pattern_mismatch at boards.0.name",
    ),
    ("a repeated name", {"boards": [ACME, {**ACME, "token": "acme2"}]}, "value_error at boards"),
    (
        "a gym name",
        {"boards": [ACME, {**ACME, "name": "gym-lever"}]},
        "value_error at boards.1.name",
    ),
    ("an eval name", {"boards": [{**ACME, "name": "gym-mimic"}]}, "value_error at boards.0.name"),
    (
        "eu on greenhouse",
        {"boards": [{**ACME, "ats": "greenhouse", "region": "eu"}]},
        "value_error at boards.0",
    ),
    (
        "an unknown region",
        {"boards": [{**ACME, "region": "us"}]},
        "literal_error at boards.0.region",
    ),
]


@pytest.mark.parametrize(
    ("content", "first"), [c[1:] for c in REFUSED], ids=[c[0] for c in REFUSED]
)
def test_the_board_file_refuses_what_the_model_forbids(
    content: object, first: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _file(tmp_path, content)
    refusal = _refusal(monkeypatch, path)
    assert str(refusal) == f"{VARIABLE} names {path}, which fails the board file's model: {first}"


HIDING: list[tuple[str, object]] = [
    ("in bytes that are not JSON", f"boards: {HIDDEN}".encode()),
    ("as a token", {"boards": [{**ACME, "token": f"{HIDDEN}.x"}]}),
    ("as an unknown field's value", {"boards": [{**ACME, "note": HIDDEN}]}),
    ("as an unknown key", {"boards": [{**ACME, HIDDEN: 1}]}),
    ("as a repeated name", {"boards": [{**ACME, "name": HIDDEN}, {**ACME, "name": HIDDEN}]}),
    ("as a gym name's token", {"boards": [{"name": "gym-lever", "ats": "lever", "token": HIDDEN}]}),
]


@pytest.mark.parametrize("content", [c[1] for c in HIDING], ids=[c[0] for c in HIDING])
def test_a_refusal_does_not_echo_the_file(
    content: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusal = _refusal(monkeypatch, _file(tmp_path, content))
    # The traceback a failed start prints, with any chained error: none, since that held the bytes.
    printed = "".join(traceback.format_exception(refusal))
    assert HIDDEN not in f"{refusal} {refusal!r} {printed}"
    assert refusal.__cause__ is None and refusal.__suppress_context__


def _no_hunt(monkeypatch: pytest.MonkeyPatch) -> list[Mapping[str, float]]:
    # The scheduler's stand-in: it records the schedule it is handed and waits for the shutdown.
    handed: list[Mapping[str, float]] = []

    async def scheduler(_path: str, schedule: Mapping[str, float], **_kwargs: Any) -> None:
        handed.append(schedule)
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "run_scheduler", scheduler)
    return handed


async def _until(handed: list[Mapping[str, float]], starts: int) -> None:
    # Bounded, so the suite never hangs on a start that never reaches the scheduler.
    for _ in range(500):
        if len(handed) >= starts:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"the scheduler was never started {starts} time(s)")


def _reads(monkeypatch: pytest.MonkeyPatch, watched: Path) -> list[Path]:
    seen: list[Path] = []
    real = Path.read_bytes

    def counting(self: Path) -> bytes:
        if self == watched:
            seen.append(self)
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", counting)
    return seen


def _start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boards: str | None) -> Path:
    db_path = tmp_path / "rex.db"
    if boards is None:
        monkeypatch.delenv("REXHUNTER_BOARDS", raising=False)
    else:
        monkeypatch.setenv("REXHUNTER_BOARDS", boards)
    monkeypatch.delenv("REXHUNTER_BRAIN", raising=False)
    monkeypatch.setattr(server, "DB_PATH", str(db_path))
    return db_path


@pytest.mark.parametrize("value", [None, ""])
async def test_live_mode_refuses_without_the_board_file_variable(
    value: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _start(tmp_path, monkeypatch, "live")
    if value is None:
        monkeypatch.delenv(VARIABLE, raising=False)
    else:
        monkeypatch.setenv(VARIABLE, value)
    _no_hunt(monkeypatch)
    with pytest.raises(RuntimeError) as caught:
        async with server.app.router.lifespan_context(server.app):
            pass
    assert str(caught.value) == f"REXHUNTER_BOARDS=live needs {VARIABLE}, the board file"
    assert not db_path.exists()  # refused before the log is opened


@pytest.mark.parametrize(
    ("where", "reason"), [("absent.json", "FileNotFoundError"), (".", "IsADirectoryError")]
)
async def test_live_mode_refuses_a_missing_file(
    where: str, reason: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = _start(tmp_path, monkeypatch, "live")
    path = tmp_path / where
    _named(monkeypatch, path)
    _no_hunt(monkeypatch)
    with pytest.raises(RuntimeError) as caught:
        async with server.app.router.lifespan_context(server.app):
            pass
    assert str(caught.value) == f"{VARIABLE} names {path}, unreadable: {reason}"
    assert not db_path.exists()


@pytest.mark.parametrize("boards", [None, "gym"])
async def test_gym_mode_never_reads_the_board_file(
    boards: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The variable names a file that is not there: a gym start that read it would be refused.
    _start(tmp_path, monkeypatch, boards)
    absent = tmp_path / "absent.json"
    _named(monkeypatch, absent)
    reads = _reads(monkeypatch, absent)
    handed = _no_hunt(monkeypatch)
    async with server.app.router.lifespan_context(server.app):
        await _until(handed, 1)
        body = bytes((await server.get_viewstate()).body).decode()
    assert set(handed[0]) == set(GYM_BOARDS)
    assert all(name in body for name in GYM_BOARDS)
    assert reads == []


async def test_the_board_file_is_read_once_per_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _start(tmp_path, monkeypatch, "live")
    euco = {"name": "euco", "ats": "lever", "token": "euco", "region": "eu"}
    path = _file(tmp_path, {"boards": [ACME, euco]})
    _named(monkeypatch, path)
    reads = _reads(monkeypatch, path)
    handed = _no_hunt(monkeypatch)
    async with server.app.router.lifespan_context(server.app):
        await _until(handed, 1)
        assert len(reads) == 1
        path.write_bytes(b"edited after the start, and not JSON")
        first = bytes((await server.get_viewstate()).body).decode()
        second = bytes((await server.get_viewstate()).body).decode()
        assert len(reads) == 1  # /viewstate reads the start's schedule, never the file
    assert list(handed[0]) == ["acme", "euco"]
    assert "acme" in first and "euco" in first and second == first
    assert not any(name in first for name in GYM_BOARDS)
    assert not hasattr(server.app.state, "schedule")  # a stopped daemon's schedule is gone

    path = _file(tmp_path, {"boards": [euco]})
    async with server.app.router.lifespan_context(server.app):
        await _until(handed, 2)
    assert len(reads) == 2 and list(handed[1]) == ["euco"]  # the next start reads it again


def _https_board(value: object) -> bool:
    return isinstance(value, Board) and value.base_url.startswith("https://")


def _https_boards(value: object) -> bool:
    # A live board alone, or one held in a mapping's values or a list, tuple or set's items.
    held: Collection[object]
    if isinstance(value, Mapping):
        held = list(value.values())  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    elif isinstance(value, list | tuple | set | frozenset):
        held = list(value)  # pyright: ignore[reportUnknownArgumentType]
    else:
        return _https_board(value)
    return any(_https_board(item) for item in held)


def _unimportable(name: str) -> None:
    raise AssertionError(f"{name} does not import, so the walk would skip what it holds")


def test_no_board_list_ships_in_the_repo() -> None:
    # No module of the package holds a mapping of live boards, the gym's and eval's being http.
    assert not hasattr(live, "LIVE_BOARDS")
    walked = pkgutil.walk_packages(rexhunter.__path__, "rexhunter.", onerror=_unimportable)
    names = ["rexhunter", *(m.name for m in walked)]
    # Every module on disk is walked: a `.py` file under the package is one name here.
    root = Path(rexhunter.__file__).parent
    on_disk = {
        ".".join(("rexhunter", *path.relative_to(root).with_suffix("").parts)).removesuffix(
            ".__init__"
        )
        for path in root.rglob("*.py")
    }
    assert sorted(names) == sorted(on_disk)
    modules: list[ModuleType] = [importlib.import_module(name) for name in names]
    held = [
        f"{module.__name__}.{name}"
        for module in modules
        for name, value in vars(module).items()
        if _https_boards(value)
    ]
    assert held == []
