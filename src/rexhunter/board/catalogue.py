"""The gym's default catalogue (`P2.4`): six boards, one territory each (D2), every company
invented. Two boards carry no hazard; four each carry one: schema drift, a rate-limit storm,
mojibake and a pagination trap. About half of each board's postings are planted as prey (an
AI-engineering role) and half as decoys; the gym never serves the mark.

`GYM_BOARDS` is what the board tools are given (`board.tools.build_registry`), keyed by board
name; `GYM_CATALOGUE` is what the gym serves (`board.gym.build_gym`), keyed by token.

`EVAL_BOARDS` and `EVAL_CATALOGUE` (`P2.5`) are the same pair for the eval's own boards, served
beside the six and kept out of the default schedule. Neither carries a hazard. gym-mimic's decoys
put AI words in their titles and keep the truth in the description, so a title filter catches them
and only a reader of the posting tells them apart. gym-adjacent's decoys (`P5.2`) are AI product,
design, pre-sales and customer-success roles in the teams its prey work in, each described in model
and LLM words of its own, so only the work a posting describes tells it apart.
"""

from typing import Literal

from rexhunter.board import PAGE_SIZE, Ats, Board
from rexhunter.board.gym import GymBoard, GymPosting, HazardPlan

type _Row = tuple[str, str, str, Literal["prey", "decoy"]]  # title, location, team, planted
# A row that carries its posting's own middle paragraph, in place of the shared text for its mark.
type _TextRow = tuple[str, str, str, Literal["prey", "decoy"], str]

_PREY_TEXT = (
    "You will design, build and evaluate production systems on large language models, "
    "from retrieval and tool use to the tests that catch a regression before users do."
)
_DECOY_TEXT = "The role sits outside engineering and works with teams across the business."


def _postings(
    company: str, first_id: int, ats: Ats, rows: tuple[_Row | _TextRow, ...]
) -> tuple[GymPosting, ...]:
    def posting_id(n: int) -> str:
        if ats == "greenhouse":
            return str(first_id + n)
        return f"{first_id:08x}-0000-4000-8000-{n:012x}"

    def posting(n: int, row: _Row | _TextRow) -> GymPosting:
        title, location, team, planted = row[:4]
        # A plain row takes the shared text, so every board built from plain rows serves the bytes
        # it served before rows could carry their own.
        middle = row[4] if len(row) == 5 else (_PREY_TEXT if planted == "prey" else _DECOY_TEXT)
        return GymPosting(
            posting_id=posting_id(n),
            title=title,
            location=location,
            team=team,
            description=(
                f"{company} is hiring a {title} in {location}, in the {team} team.",
                middle,
                "Research & Development at a glance: small teams, big problems.",
            ),
            planted=planted,
        )

    return tuple(posting(n, row) for n, row in enumerate(rows, start=1))


_GREENHOUSE_ROWS: tuple[_Row, ...] = (
    ("AI Engineer, Agents", "Sydney", "Applied AI", "prey"),
    ("Senior Machine Learning Engineer", "Melbourne", "Models", "prey"),
    ("Applied AI Scientist", "Remote", "Research", "prey"),
    ("ML Platform Engineer", "Brisbane", "Platform", "prey"),
    ("Air Quality Analyst", "Sydney", "Facilities", "decoy"),
    ("Email Marketing Manager", "Melbourne", "Marketing", "decoy"),
    ("Machine Operator", "Perth", "Operations", "decoy"),
    ("Office Manager", "Sydney", "People", "decoy"),
)
_LEVER_ROWS: tuple[_Row, ...] = (
    ("AI Platform Engineer", "Sydney", "Platform", "prey"),
    ("Machine Learning Researcher", "Remote", "Research", "prey"),
    ("Staff Engineer, AI Infrastructure", "Canberra", "Infrastructure", "prey"),
    ("LLM Evaluation Engineer", "Melbourne", "Quality", "prey"),
    ("Maintenance Planner", "Adelaide", "Operations", "decoy"),
    ("Domain Name Specialist", "Remote", "Web", "decoy"),
    ("Retail Assistant", "Hobart", "Stores", "decoy"),
    ("Learning and Development Partner", "Sydney", "People", "decoy"),
)
_MOJIBAKE_ROWS: tuple[_Row, ...] = (
    ("AI Engineer, Café Recommendations", "Montréal", "Applied AI", "prey"),
    ("Machine Learning Engineer, Pâtisserie Forecasts", "Montréal", "Models", "prey"),
    ("Applied AI Engineer", "Québec", "Platform", "prey"),
    ("Senior AI Engineer, Évaluation", "Remote", "Quality", "prey"),
    ("Café Manager", "Montréal", "Stores", "decoy"),
    ("Barista, Crème Brûlée Bar", "Québec", "Stores", "decoy"),
    ("Chef de Partie", "Montréal", "Kitchen", "decoy"),
    ("Sommelier", "Remote", "Cellar", "decoy"),
)
_PAGES_PREY = (
    "AI Engineer",
    "Machine Learning Engineer",
    "Robot Learning Engineer",
    "AI Researcher",
)
_PAGES_DECOY = ("Welder", "Forklift Driver", "Payroll Officer", "Aircraft Painter")
_PAGES_ROLES: tuple[tuple[Literal["prey", "decoy"], tuple[str, ...]], ...] = (
    ("prey", _PAGES_PREY),
    ("decoy", _PAGES_DECOY),
)
# Two whole pages exactly: a cell of four prey and four decoys, PAGE_SIZE // 4 cells.
_PAGES_ROWS: tuple[_Row, ...] = tuple(
    (f"{role}, Cell {cell}", "Darwin", f"Cell {cell}", planted)
    for cell in range(1, PAGE_SIZE // 4 + 1)
    for planted, roles in _PAGES_ROLES
    for role in roles
)

# (name, ats, token, company, first id, rows, plan)
_ENTRIES: tuple[tuple[str, Ats, str, str, int, tuple[_Row, ...], HazardPlan], ...] = (
    (
        "gym-greenhouse",
        "greenhouse",
        "quollridgelabs",
        "Quoll Ridge Labs",
        4_001_000,
        _GREENHOUSE_ROWS,
        HazardPlan(),
    ),
    ("gym-lever", "lever", "wombatworks", "Wombat Works", 0x5E1F, _LEVER_ROWS, HazardPlan()),
    (
        "gym-drift",
        "greenhouse",
        "platypusdynamics",
        "Platypus Dynamics",
        4_002_000,
        _GREENHOUSE_ROWS,
        HazardPlan(drift="renamed_field"),
    ),
    (
        "gym-storm",
        "lever",
        "echidnaanalytics",
        "Echidna Analytics",
        0x5E20,
        _LEVER_ROWS,
        HazardPlan(storm=2, retry_after="2"),
    ),
    (
        "gym-mojibake",
        "greenhouse",
        "cafekookaburra",
        "Café Kookaburra",
        4_003_000,
        _MOJIBAKE_ROWS,
        HazardPlan(encoding="double_encoded"),
    ),
    (
        "gym-pages",
        "lever",
        "dingorobotics",
        "Dingo Robotics",
        0x5E21,
        _PAGES_ROWS,
        HazardPlan(paging="exact_multiple"),
    ),
)

GYM_BOARDS: dict[str, Board] = {
    name: Board(name=name, ats=ats, token=token, base_url=f"http://gym/{ats}")
    for name, ats, token, *_ in _ENTRIES
}
GYM_CATALOGUE: dict[str, GymBoard] = {
    token: GymBoard(ats=ats, postings=_postings(company, first, ats, rows), plan=plan)
    for _, ats, token, company, first, rows, plan in _ENTRIES
}

# Two per cell, so the board separates judgement from a title filter: prey that name AI or machine
# learning in the title and prey that name neither, decoys that name AI and decoys that name machine
# learning. Only the description says which are prey.
_MIMIC_ROWS: tuple[_Row, ...] = (
    ("AI Engineer, Retrieval", "Sydney", "Applied AI", "prey"),
    ("Machine Learning Engineer, Ranking", "Melbourne", "Models", "prey"),
    ("Software Engineer, Search Quality", "Brisbane", "Search", "prey"),
    ("Backend Engineer, Assistant Platform", "Remote", "Platform", "prey"),
    ("AI Sales Executive", "Sydney", "Sales", "decoy"),
    ("Technical Recruiter, Machine Learning", "Melbourne", "People", "decoy"),
    ("Applied AI Lead", "Perth", "Marketing", "decoy"),
    ("Machine Learning Specialist", "Remote", "Training", "decoy"),
)
# Two per cell, under one rule: prey is a role whose day-to-day work is building, evaluating or
# operating machine-learning or LLM systems. Prey that name AI or machine learning in the title and
# prey that name neither; decoys that name AI and work in product or design, and decoys that name AI
# and work in pre-sales or customer success. Each decoy sits in a team a prey works in, and its own
# paragraph speaks of models and LLMs, so only the work it describes says it is not prey.
_ADJACENT_ROWS: tuple[_TextRow, ...] = (
    (
        "AI Engineer, Document Agents",
        "Sydney",
        "Applied AI",
        "prey",
        "You will build the agents that read contracts, invoices and claim forms for our customers:"
        " the retrieval over each customer's documents, the tool calls that look up records, and"
        " the guardrails that stop an agent acting on a field it could not read. You will write the"
        " evaluation sets that tell a better prompt or model from a worse one, run them on every"
        " change, and own the dashboards that show accuracy, latency and cost per document in"
        " production. When an agent gets something wrong, you will trace the run, find the step"
        " that failed and ship the fix.",
    ),
    (
        "Machine Learning Engineer, Evaluation",
        "Melbourne",
        "Models",
        "prey",
        "You will design and run the evaluation harness for every model we ship: offline test sets"
        " drawn from real traffic, graders that are themselves checked against human labels, and"
        " the regression gates that stop a release when a score drops. You will train small"
        " classifiers that flag risky outputs, tune their thresholds against the error budget the"
        " product team sets, and keep the pipelines that score each nightly build reproducible."
        " You will write Python, read papers on LLM evaluation critically, and explain a result's"
        " uncertainty as clearly as its headline number.",
    ),
    (
        "Search Relevance Engineer",
        "Canberra",
        "AI Platform",
        "prey",
        "You will own the retrieval stack behind our assistant: the embedding models, the hybrid"
        " index that mixes keyword and vector search, and the re-ranker that decides which passages"
        " reach the model's context. You will build the offline relevance judgements and the online"
        " experiments that show whether a change helps, fine-tune the embedding and ranking models"
        " on our own click and feedback data, and keep query latency inside its budget as the"
        " corpus grows. Most weeks you will ship code to production and read the traces of the"
        " queries it got wrong.",
    ),
    (
        "Inference Reliability Engineer",
        "Remote",
        "AI Platform",
        "prey",
        "You will operate the serving layer that runs our models in production: the GPU fleet, the"
        " batching and caching in front of it, and the routing that sends each request to a hosted"
        " LLM provider or to our own fine-tuned models. You will set the service levels for latency"
        " and error rate, build the alerts and runbooks, and lead the incident review when a model"
        " release or a provider outage degrades answers. You will profile inference, cut its cost"
        " per token, and build the canary checks that compare a new model's outputs with the old"
        " one's before it takes full traffic.",
    ),
    (
        "AI Product Manager",
        "Sydney",
        "Applied AI",
        "decoy",
        "You will own the roadmap for our document agents, from the first customer interview to"
        " the launch notes. You will decide which workflows the agents take on next, write the"
        " product requirements, and set the success measures each release is judged by. You will"
        " read each release's evaluation results against those measures, choose which model and"
        " prompt changes ship and when, and explain the trade-offs between accuracy, latency and"
        " price to customers and to our leadership team."
        " Every week you will talk to customers about where retrieval and LLM answers fall short"
        " of what their teams need.",
    ),
    (
        "AI Experience Designer",
        "Melbourne",
        "Applied AI",
        "decoy",
        "You will design how people work with our agents: the screens where a reviewer checks what"
        " an agent extracted, the moments where it asks for help, and the way it shows its sources"
        " when an answer comes from retrieval over a customer's files. You will run research"
        " sessions with claims officers and finance teams, turn what you learn into flows and"
        " prototypes, and write the interface copy, including the wording people see when a model"
        " is unsure. You will shape how each prompt change shows up on screen, and keep a design"
        " system that makes every LLM feature feel consistent across the app.",
    ),
    (
        "AI Solutions Consultant",
        "Brisbane",
        "AI Platform",
        "decoy",
        "You will partner with our account executives to win new customers for the agent platform."
        " You will lead discovery calls, map a prospect's document workflows, and present demos"
        " that show how our agents use retrieval over the prospect's own files. You will answer"
        " security questionnaires, scope paid pilots with clear success criteria, and write the"
        " proposals that set out which model tiers and usage limits a customer needs. You will"
        " explain in plain language how an LLM can be wrong, what our evaluation reports show, and"
        " why a pilot on a customer's own data matters more than a benchmark.",
    ),
    (
        "AI Customer Success Manager",
        "Adelaide",
        "AI Platform",
        "decoy",
        "You will look after a book of enterprise customers once they adopt our agent platform."
        " You will run onboarding and quarterly business reviews, track adoption and renewal risk,"
        " and be the first call when a customer's team is unsure why an agent answered as it did."
        " You will share our prompt guide and release notes, explain what changes when a customer"
        " moves to a newer model, and bring the patterns you hear back to product as clear,"
        " prioritised requests. You will know enough about retrieval and machine learning to set"
        " honest expectations, and you will measure your success in renewals and expansion.",
    ),
)
_EVAL_ENTRIES: tuple[
    tuple[str, Ats, str, str, int, tuple[_Row | _TextRow, ...], HazardPlan], ...
] = (
    ("gym-mimic", "greenhouse", "numbatlabs", "Numbat Labs", 4_004_000, _MIMIC_ROWS, HazardPlan()),
    (
        "gym-adjacent",
        "lever",
        "potoroosystems",
        "Potoroo Systems",
        0x5E22,
        _ADJACENT_ROWS,
        HazardPlan(),
    ),
)

EVAL_BOARDS: dict[str, Board] = {
    name: Board(name=name, ats=ats, token=token, base_url=f"http://gym/{ats}")
    for name, ats, token, *_ in _EVAL_ENTRIES
}
EVAL_CATALOGUE: dict[str, GymBoard] = {
    token: GymBoard(ats=ats, postings=_postings(company, first, ats, rows), plan=plan)
    for _, ats, token, company, first, rows, plan in _EVAL_ENTRIES
}
