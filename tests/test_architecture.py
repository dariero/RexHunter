"""The import layers of Rex's modules, read from their source.

The contracts sit at the bottom: the events, the error taxonomy, the decision types and the registry
of parked runs import nothing of Rex's but the events, so any module can name an error or a decision
without importing the engine. The board modules and the provider adapter sit above the contracts and
never import the engine (the loop, the scheduler) or what composes it (the stub, the server, the
wiring). The loop imports no adapter and nothing that drives or composes it.

Each module's imports are read with `ast`, never by importing the module: every import counts, one
inside a function and a lazy one included, and `from rexhunter import x` counts as the module
`rexhunter.x`. A relative import would read as nothing, so one fails the test. The board modules are
found by listing the package, so a new one is checked with no edit here.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "src" / "rexhunter"
CONTRACTS = ("events", "errors", "decisions", "parking")
ADAPTERS = [*sorted((SRC / "board").rglob("*.py")), *sorted((SRC / "brain").rglob("*.py"))]
# The engine and what composes it: no adapter imports one.
ABOVE_THE_ADAPTERS = {"loop", "scheduler", "stub", "server", "wiring"}
# The adapters, what composes the loop and what drives it: the loop imports none.
OUTSIDE_THE_LOOP = {"brain", "board", "server", "stub", "wiring", "scheduler"}


def _imports(path: Path) -> set[str]:
    """The Rex modules `path` imports, each named by its first part after `rexhunter.`."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name}:{node.lineno} is a relative import"
            module = node.module or ""
            names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
        else:
            continue
        found.update(name.split(".")[1] for name in names if name.startswith("rexhunter."))
    return found


@pytest.mark.parametrize("name", CONTRACTS)
def test_a_contract_imports_nothing_of_rex_but_the_events(name: str) -> None:
    path = SRC / f"{name}.py"
    assert path.is_file()
    assert _imports(path) - {name, "events"} == set()


@pytest.mark.parametrize("path", ADAPTERS, ids=[str(p.relative_to(SRC)) for p in ADAPTERS])
def test_an_adapter_imports_no_engine_and_no_composition(path: Path) -> None:
    assert _imports(path) & ABOVE_THE_ADAPTERS == set()


def test_the_loop_imports_no_adapter_and_nothing_above_it() -> None:
    assert _imports(SRC / "loop.py") & OUTSIDE_THE_LOOP == set()
