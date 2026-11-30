"""gym-adjacent (`P5.2`): an eval board whose decoys read like AI work.

A live hunt on 30 Nov 2026 caught AI-titled roles whose work is not engineering. gym-mimic cannot
show that miss: each of its decoys says in its own text, and in its team, that it sits outside
engineering. gym-adjacent's decoys are an AI product manager, an AI experience designer, an AI
solutions consultant and an AI customer success manager, each in a team a prey works in and each
with a paragraph of its own in model and LLM words. One rule marks every posting: prey is a role
whose day-to-day work is building, evaluating or operating machine-learning or LLM systems.

It is a clean Lever board in the eval catalogue, served beside the six and gym-mimic and never
scheduled, and every older board serves the bytes it served before, pinned by digest. The names
are looked up inside each test, so on a tree without the board each test fails on its own line.
Every request goes to the in-process gym; nothing reaches a network.
"""

import hashlib
import re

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

NAME = "gym-adjacent"
TOKEN = "potoroosystems"
# The design's table, in order: title, location, team, planted.
ROWS = [
    ("AI Engineer, Document Agents", "Sydney", "Applied AI", "prey"),
    ("Machine Learning Engineer, Evaluation", "Melbourne", "Models", "prey"),
    ("Search Relevance Engineer", "Canberra", "AI Platform", "prey"),
    ("Inference Reliability Engineer", "Remote", "AI Platform", "prey"),
    ("AI Product Manager", "Sydney", "Applied AI", "decoy"),
    ("AI Experience Designer", "Melbourne", "Applied AI", "decoy"),
    ("AI Solutions Consultant", "Brisbane", "AI Platform", "decoy"),
    ("AI Customer Success Manager", "Adelaide", "AI Platform", "decoy"),
]
# The shared middle paragraphs every older board's postings carry, which no posting here does.
PREY_TEXT = (
    "You will design, build and evaluate production systems on large language models, from "
    "retrieval and tool use to the tests that catch a regression before users do."
)
DECOY_TEXT = "The role sits outside engineering and works with teams across the business."
CLOSING = "Research & Development at a glance: small teams, big problems."
# Words of AI work, at least three of which each decoy's own paragraph uses.
AI_TERMS = ("model", "LLM", "evaluation", "prompt", "retrieval", "agent", "machine learning")


def names_ai(title: str) -> bool:
    # Plain substrings, so "GenAI" or "LLMs" in a title counts as naming AI.
    return any(word in title for word in ("AI", "ML", "LLM")) or "machine learning" in title.lower()


# Each older board's served bytes as e1e9f98's gym sent them: every list page the board tools ask
# for and every posting, each URL with its body, from a fresh gym past any storm.
SERVED_SHA256 = {
    "gym-greenhouse": "83b066eca3b3559d7fb0de0f4d4c66d716ef3a61451408e83bd2f699ddd90a3c",
    "gym-lever": "cccb7bb657cbe264e9c2fd259f9a9ab1be7ec3c550a638605e85676e23102bb6",
    "gym-drift": "e2648896ee86e10aad835a84fd190ea2558e90b92c6f4822e273b661eb35a111",
    "gym-storm": "2d490113ce15dc9b590f10406e462da6031136835100c6bc754ea353b8a81a7c",
    "gym-mojibake": "220ede757febb0227e253a7c012eaeeacc6c42612217a1dc8849876fbea47756",
    "gym-pages": "9e8bd8267ea4344eda9a213818b81735720491ed0e600deafe8768240db45fe2",
    "gym-mimic": "451bb9c3983bea1a27c1ad99ddd4963d9566dc967184732a68ebd3b2a9fb9804",
}


def _postings() -> tuple[GymPosting, ...]:
    from rexhunter.board.catalogue import EVAL_CATALOGUE

    return EVAL_CATALOGUE[TOKEN].postings


def test_gym_adjacent_is_an_eval_board_off_the_schedule() -> None:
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
    build_gym(GYM_CATALOGUE | EVAL_CATALOGUE)

    # The wave hunts it after gym-mimic, with gym-ledger last, and expects it to complete; its score
    # reads the marks the catalogue plants, as every board's does.
    assert eval_wave.TERRITORIES[-3:] == ("gym-mimic", NAME, "gym-ledger")
    assert expected_outcome(NAME) == COMPLETED
    assert sorted(mark for key, mark in MARKS.items() if key[0] == NAME) == (
        ["decoy"] * 4 + ["prey"] * 4
    )


def test_gym_adjacent_has_two_postings_per_cell() -> None:
    postings = _postings()
    assert [(p.title, p.location, p.team, p.planted) for p in postings] == ROWS
    assert [p.posting_id for p in postings] == [
        f"00005e22-0000-4000-8000-{n:012x}" for n in range(1, 9)
    ]

    # Two prey whose titles name AI or machine learning and two whose titles name none of AI, ML,
    # machine learning or LLM; four decoys whose titles name AI, two in product or design and two
    # in pre-sales or customer success.
    cells = [(p.planted, names_ai(p.title)) for p in postings]
    assert cells == [("prey", True)] * 2 + [("prey", False)] * 2 + [("decoy", True)] * 4
    # The keyword baseline takes the two prey it can see by title and every decoy.
    assert [matches(p.title) for p in postings] == [True, True, False, False] + [True] * 4

    # The opening and closing lines are every board's; the middle paragraph is each posting's own.
    middles = [p.description[1] for p in postings]
    for p in postings:
        assert p.description == (
            f"Potoroo Systems is hiring a {p.title} in {p.location}, in the {p.team} team.",
            p.description[1],
            CLOSING,
        )
        assert 400 <= len(p.description[1]) <= 900
        assert p.description[1] not in (PREY_TEXT, DECOY_TEXT)
    assert len(set(middles)) == len(middles)


def test_no_decoy_team_differs_from_every_prey_team() -> None:
    # A team says nothing a decoy's work does not: each decoy sits in a team a prey works in.
    postings = _postings()
    prey_teams = {p.team for p in postings if p.planted == "prey"}
    assert {p.team for p in postings if p.planted == "decoy"} <= prey_teams


def test_adjacent_decoys_speak_of_ai_work() -> None:
    decoys = [p for p in _postings() if p.planted == "decoy"]
    assert len(decoys) == 4
    for p in decoys:
        middle = p.description[1]
        used = [t for t in AI_TERMS if re.search(rf"\b{t}", middle, re.IGNORECASE)]
        assert len(used) >= 3, (p.title, used)
        assert middle != DECOY_TEXT
        assert "outside engineering" not in " ".join(p.description)
        # Naming engineers as another group would say, outside the work, that the role is not one.
        assert "engineer" not in middle.lower()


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


async def test_every_existing_board_serves_the_same_bytes() -> None:
    from rexhunter.board.catalogue import EVAL_BOARDS

    # gym-ledger came after it (`P5.2`); tests/test_gym_ledger.py pins this board's bytes.
    assert set(SERVED_SHA256) == set(GYM_BOARDS | EVAL_BOARDS) - {NAME, "gym-ledger"}
    assert {name: await _served(name) for name in SERVED_SHA256} == SERVED_SHA256
