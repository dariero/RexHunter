"""The live boards (`P5.1`): Greenhouse and Lever boards on their public job board APIs.

`live_client` is the board client for them. It sends GET only and follows no redirect, as every
board client does, and it refuses a URL whose scheme is not https, whose host is not in
`LIVE_HOSTS`, or that carries userinfo or a port other than 443, before any request is sent
(invariant 4). Its transport is injected, as every board client's is: the network one comes from
`provider.live_transport`, the one place a real transport is built. The gym client never gets it.

The repo holds no board list (`P5.1d`): which employers' boards a job-hunting agent watches is
Darie's, and the repo is public. A live daemon reads its boards from a local JSON file that the
variable `REXHUNTER_LIVE_BOARDS` names, once per start (`load_live_boards`). The file's bytes cross
one strict model (invariant 3): `{"boards": [{"name": …, "ats": …, "token": …, "region": …}]}`, one
territory each. An entry names no host: its host is chosen from `LIVE_HOSTS` by its `ats` and its
`region` (`global` unless given; `eu` is Lever's only), so a loaded board is always https on an
allowlisted host of its own shape, and `live_client`'s refusal stays the second check.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, Self

import httpx2
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from rexhunter.board import Ats, Board
from rexhunter.board.catalogue import EVAL_BOARDS, GYM_BOARDS
from rexhunter.board.client import BoardClient

# The hosts of the Greenhouse Job Board API and of the Lever Postings API, global and EU, as
# re-read on 27 Nov 2026: public, unauthenticated GETs.
LIVE_HOSTS = frozenset({"boards-api.greenhouse.io", "api.lever.co", "api.eu.lever.co"})

BOARD_FILE_VARIABLE = "REXHUNTER_LIVE_BOARDS"

type Region = Literal["global", "eu"]

# The one map from an entry to its host. Greenhouse documents one host, so `eu` has none there.
_HOSTS: Mapping[tuple[Ats, Region], str] = {
    ("greenhouse", "global"): "boards-api.greenhouse.io",
    ("lever", "global"): "api.lever.co",
    ("lever", "eu"): "api.eu.lever.co",
}

# A restart derives each territory's first hunt from its runs by name, so a live board may not
# take a gym or eval board's name.
_TAKEN = frozenset(GYM_BOARDS) | frozenset(EVAL_BOARDS)


class _Entry(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    name: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")]
    ats: Ats
    token: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,100}$")]
    region: Region = "global"

    # These two checks and `LiveBoardsFile`'s fail as `value_error`, and the location tells them
    # apart: `boards.<i>.name` for a taken name, `boards.<i>` for a pair with no host, `boards`
    # for a repeated name.
    @field_validator("name")
    @classmethod
    def _not_taken(cls, name: str) -> str:
        if name in _TAKEN:
            raise ValueError("a gym or eval board has this name")
        return name

    @model_validator(mode="after")
    def _has_a_host(self) -> Self:
        if (self.ats, self.region) not in _HOSTS:
            raise ValueError("this ats has no host in this region")
        return self


class LiveBoardsFile(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    boards: Annotated[list[_Entry], Field(min_length=1)]

    @field_validator("boards")
    @classmethod
    def _names_unique(cls, boards: list[_Entry]) -> list[_Entry]:
        if len({entry.name for entry in boards}) < len(boards):
            raise ValueError("two boards share a name")
        return boards


# The names a refusal may show: a location part that is not one of them, as an unknown key in the
# file, is the file's own text.
_FIELDS = frozenset(LiveBoardsFile.model_fields) | frozenset(_Entry.model_fields)


def _where(loc: tuple[int | str, ...]) -> str:
    parts = [str(p) if isinstance(p, int) or p in _FIELDS else "<key>" for p in loc]
    return ".".join(parts) or "the file"


def load_live_boards() -> Mapping[str, Board]:
    """The live boards in the file `REXHUNTER_LIVE_BOARDS` names, keyed by name, in file order.

    Each refusal is a `RuntimeError` that names the variable or the path and carries none of the
    file's text: for a model failure, the first error's location and type only, and no chained
    error, whose text would hold the bytes."""
    value = os.environ.get(BOARD_FILE_VARIABLE)
    if not value:
        raise RuntimeError(f"REXHUNTER_BOARDS=live needs {BOARD_FILE_VARIABLE}, the board file")
    path = Path(value).expanduser()
    try:
        raw = path.read_bytes()
    except OSError as exc:
        reason = type(exc).__name__
        raise RuntimeError(f"{BOARD_FILE_VARIABLE} names {path}, unreadable: {reason}") from None
    try:
        entries = LiveBoardsFile.model_validate_json(raw).boards
    except ValidationError as exc:
        first = exc.errors(include_url=False, include_context=False, include_input=False)[0]
        refusal = f"{BOARD_FILE_VARIABLE} names {path}, which fails the board file's model"
        raise RuntimeError(f"{refusal}: {first['type']} at {_where(first['loc'])}") from None
    return {
        e.name: Board(e.name, e.ats, e.token, f"https://{_HOSTS[(e.ats, e.region)]}")
        for e in entries
    }


def live_client(transport: httpx2.AsyncBaseTransport) -> BoardClient:
    return BoardClient(transport, allowed_hosts=LIVE_HOSTS)
