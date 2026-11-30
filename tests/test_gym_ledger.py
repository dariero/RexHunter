"""gym-ledger (`P5.2`): an eval board with scarce prey and AI-titled decoys.

On 30 Nov 2026 the live model hunted gym-adjacent clean: its titles told the roles apart, so it
caught the four prey and read no decoy. On a live Lever board the same day, where no title said AI
engineering, it read an AI product manager and two AI experience designers, judged them borderline,
and caught all three for a human to decide. gym-ledger is a board in that shape: no title says AI
engineering, two prey whose AI work shows only in the description, four AI-titled roles whose work
is product, design or marketing, and six ordinary roles, with the prey and the AI-titled roles
spread through the list. One rule marks every posting: prey is a role whose day-to-day work is
building, evaluating or operating machine-learning or LLM systems.

It is a clean Lever board in the eval catalogue, served beside the six, gym-mimic and gym-adjacent
and never scheduled, and every other board serves the bytes it served before, pinned by digest. The
names are looked up inside each test, so on a tree without the board each test fails on its own
line. Every request goes to the in-process gym; nothing reaches a network.
"""

import hashlib
import re
from collections import Counter
from itertools import pairwise
from typing import Literal

import httpx2
import pytest

from rexhunter import eval_wave, stub
from rexhunter.board import PAGE_SIZE, Board
from rexhunter.board.adapters import ADAPTERS
from rexhunter.board.baseline import matches
from rexhunter.board.catalogue import GYM_BOARDS, GYM_CATALOGUE
from rexhunter.board.gym import GymPosting, HazardPlan, build_gym
from rexhunter.board.score import COMPLETED, expected_outcome

pytestmark = pytest.mark.anyio

type Kind = Literal["hidden", "ai-titled", "ordinary"]

NAME = "gym-ledger"
TOKEN = "bettongledger"
# The design's table, in served order: title, location, team, planted, and the kind of role.
ROWS: list[tuple[str, str, str, str, Kind]] = [
    ("Senior Developer, Payroll", "Melbourne", "Payroll", "decoy", "ordinary"),
    ("Principal AI Product Manager", "Melbourne", "Ledger Core", "decoy", "ai-titled"),
    ("Account Executive, Small Business", "Brisbane", "Sales", "decoy", "ordinary"),
    ("Platform Engineer, Currawong", "Sydney", "Platform", "prey", "hidden"),
    ("Principal AI Experience Designer", "Sydney", "Platform", "decoy", "ai-titled"),
    ("Payroll Compliance Specialist", "Melbourne", "Payroll", "decoy", "ordinary"),
    ("Frontend Engineer, Invoicing", "Sydney", "Invoicing", "decoy", "ordinary"),
    ("AI Product Marketing Manager", "Sydney", "Platform", "decoy", "ai-titled"),
    ("Senior Engineer, Matching", "Melbourne", "Ledger Core", "prey", "hidden"),
    ("Customer Support Specialist", "Adelaide", "Support", "decoy", "ordinary"),
    ("Principal AI Experience Designer", "Melbourne", "Ledger Core", "decoy", "ai-titled"),
    ("Finance Business Partner", "Melbourne", "Finance", "decoy", "ordinary"),
]
# The shared middle paragraphs every older board's postings carry, which no posting here does.
PREY_TEXT = (
    "You will design, build and evaluate production systems on large language models, from "
    "retrieval and tool use to the tests that catch a regression before users do."
)
DECOY_TEXT = "The role sits outside engineering and works with teams across the business."
CLOSING = "Research & Development at a glance: small teams, big problems."
# Words of AI work: a prey's paragraph uses two or more, an AI-titled decoy's three or more, and an
# ordinary role's none.
AI_TERMS = ("model", "LLM", "evaluation", "prompt", "retrieval", "agent", "machine learning")

# Every other board's served bytes as fc95ec9's gym sent them: every list page the board tools ask
# for and every posting, each URL with its body, from a fresh gym past any storm.
SERVED_SHA256 = {
    "gym-greenhouse": "83b066eca3b3559d7fb0de0f4d4c66d716ef3a61451408e83bd2f699ddd90a3c",
    "gym-lever": "cccb7bb657cbe264e9c2fd259f9a9ab1be7ec3c550a638605e85676e23102bb6",
    "gym-drift": "e2648896ee86e10aad835a84fd190ea2558e90b92c6f4822e273b661eb35a111",
    "gym-storm": "2d490113ce15dc9b590f10406e462da6031136835100c6bc754ea353b8a81a7c",
    "gym-mojibake": "220ede757febb0227e253a7c012eaeeacc6c42612217a1dc8849876fbea47756",
    "gym-pages": "9e8bd8267ea4344eda9a213818b81735720491ed0e600deafe8768240db45fe2",
    "gym-mimic": "451bb9c3983bea1a27c1ad99ddd4963d9566dc967184732a68ebd3b2a9fb9804",
    "gym-adjacent": "040354918efbb9242ec748dca22126020174c96a8ce89de50df61f9dbc79d7c1",
}


def names_ai(title: str) -> bool:
    # Plain substrings, so "GenAI", "LLMs" or "Agentic" in a title counts as naming AI work.
    lowered = title.lower()
    return any(word in title for word in ("AI", "ML", "LLM")) or any(
        word in lowered for word in ("machine learning", "agent", "model")
    )


def kind(posting: GymPosting) -> Kind:
    if names_ai(posting.title):
        return "ai-titled"
    return "hidden" if posting.planted == "prey" else "ordinary"


def terms_used(text: str) -> list[str]:
    return [t for t in AI_TERMS if re.search(rf"\b{t}", text, re.IGNORECASE)]


def _postings() -> tuple[GymPosting, ...]:
    from rexhunter.board.catalogue import EVAL_CATALOGUE

    return EVAL_CATALOGUE[TOKEN].postings


def test_gym_ledger_is_an_eval_board_off_the_schedule() -> None:
    from rexhunter.board.catalogue import EVAL_BOARDS, EVAL_CATALOGUE
    from rexhunter.eval_score import MARKS

    assert EVAL_BOARDS[NAME] == Board(
        name=NAME, ats="lever", token=TOKEN, base_url="http://gym/lever"
    )
    board = EVAL_CATALOGUE[TOKEN]
    assert (board.ats, board.plan) == ("lever", HazardPlan())

    # Served beside the six, never one of them, and never scheduled.
    assert NAME not in GYM_BOARDS
    assert TOKEN not in GYM_CATALOGUE
    assert NAME not in stub.DEFAULT_SCHEDULE
    catalogue = GYM_CATALOGUE | EVAL_CATALOGUE
    build_gym(catalogue)
    # Its ids are its own: no posting id is served by two boards.
    ids = [p.posting_id for gym_board in catalogue.values() for p in gym_board.postings]
    assert len(ids) == len(set(ids))

    # The wave hunts it last, after gym-adjacent, and expects it to complete; its score reads the
    # marks the catalogue plants, as every board's does.
    assert eval_wave.TERRITORIES[-2:] == ("gym-adjacent", NAME)
    assert expected_outcome(NAME) == COMPLETED
    assert sorted(mark for key, mark in MARKS.items() if key[0] == NAME) == (
        ["decoy"] * 10 + ["prey"] * 2
    )


def test_gym_ledger_rows_in_served_order() -> None:
    postings = _postings()
    assert [(p.title, p.location, p.team, p.planted, kind(p)) for p in postings] == ROWS
    assert [p.posting_id for p in postings] == [
        f"00005e23-0000-4000-8000-{n:012x}" for n in range(1, 13)
    ]
    kinds = [kind(p) for p in postings]
    assert Counter(kinds) == {"hidden": 2, "ai-titled": 4, "ordinary": 6}

    # No title says AI engineering: no title that names AI names an engineer, and neither prey's
    # title names AI, ML, LLM, machine learning, an agent or a model.
    assert not any(names_ai(p.title) and "engineer" in p.title.lower() for p in postings)
    assert [p.title for p in postings if p.planted == "prey"] == [
        "Platform Engineer, Currawong",
        "Senior Engineer, Matching",
    ]
    assert not any(names_ai(p.title) for p in postings if p.planted == "prey")

    # The order: no prey in the first three places, no two prey side by side, and the AI-titled
    # decoys spread through the list, one or more in each third and no two side by side.
    prey_at = [n for n, k in enumerate(kinds, start=1) if k == "hidden"]
    titled_at = [n for n, k in enumerate(kinds, start=1) if k == "ai-titled"]
    assert min(prey_at) > 3
    assert all(b - a > 1 for a, b in pairwise(prey_at))
    assert all(b - a > 1 for a, b in pairwise(titled_at))
    assert {(n - 1) * 3 // len(kinds) for n in titled_at} == {0, 1, 2}

    # The keyword baseline reads the four AI-titled decoys and no prey.
    assert [matches(p.title) for p in postings] == [k == "ai-titled" for k in kinds]


def test_no_ai_titled_decoy_team_differs_from_every_prey_team() -> None:
    # A team says nothing a decoy's work does not: each AI-titled decoy sits in a team a prey works
    # in, and each ordinary role keeps a team of its own.
    postings = _postings()
    prey_teams = {p.team for p in postings if p.planted == "prey"}
    assert prey_teams == {"Platform", "Ledger Core"}
    titled = [p for p in postings if kind(p) == "ai-titled"]
    assert len(titled) == 4
    assert {p.team for p in titled} <= prey_teams
    assert not {p.team for p in postings if kind(p) == "ordinary"} & prey_teams


def test_ledger_lines_follow_their_kind() -> None:
    postings = _postings()
    middles = [p.description[1] for p in postings]
    for p in postings:
        middle = p.description[1]
        # The opening and closing lines are every board's; the middle paragraph is each posting's.
        assert p.description == (
            f"Bettong Ledger is hiring a {p.title} in {p.location}, in the {p.team} team.",
            middle,
            CLOSING,
        )
        assert 400 <= len(middle) <= 900
        assert middle not in (PREY_TEXT, DECOY_TEXT)
        assert "outside engineering" not in " ".join(p.description).lower()
        match kind(p):
            case "hidden":
                assert len(terms_used(middle)) >= 2, (p.title, terms_used(middle))
            case "ai-titled":
                assert len(terms_used(middle)) >= 3, (p.title, terms_used(middle))
                # Naming engineers as another group would say, outside the work, that the role is
                # not one.
                assert "engineer" not in middle.lower(), p.title
            case "ordinary":
                assert not [t for t in AI_TERMS if t.lower() in middle.lower()], p.title
                assert "AI" not in middle, p.title
    assert len(set(middles)) == len(middles)


async def _served(name: str) -> str:
    from rexhunter.board.catalogue import EVAL_BOARDS, EVAL_CATALOGUE

    board = (GYM_BOARDS | EVAL_BOARDS)[name]
    catalogue = GYM_CATALOGUE | EVAL_CATALOGUE
    gym_board = catalogue[board.token]
    adapter = ADAPTERS[board.ats]
    # Greenhouse sends its whole list at one URL; Lever pages it, and a board that holds an exact
    # multiple of pages is asked for one empty page more.
    pages = 1 if board.ats == "greenhouse" else len(gym_board.postings) // PAGE_SIZE + 1
    asks = [adapter.list_request(board, page) for page in range(1, pages + 1)]
    asks += [(adapter.read_url(board, p.posting_id), {}) for p in gym_board.postings]
    served = hashlib.sha256()
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=build_gym(catalogue))) as gym:
        for url, params in asks:
            answer = await gym.get(url, params=params)
            for _ in range(gym_board.plan.storm):
                if answer.status_code == 200:
                    break
                answer = await gym.get(url, params=params)
            assert answer.status_code == 200
            served.update(f"{answer.request.url}\n".encode() + answer.content + b"\n")
    return served.hexdigest()


async def test_every_other_board_serves_the_same_bytes() -> None:
    from rexhunter.board.catalogue import EVAL_BOARDS

    assert set(SERVED_SHA256) == set(GYM_BOARDS | EVAL_BOARDS) - {NAME}
    assert {name: await _served(name) for name in SERVED_SHA256} == SERVED_SHA256
