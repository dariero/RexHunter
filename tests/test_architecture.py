"""The import layers of Rex's modules, read from their source.

The contracts sit at the bottom: the events, the error taxonomy, the decision types and the registry
of parked runs import nothing of Rex's but the events, so any module can name an error or a decision
without importing the engine. The board modules and the provider adapter sit above the contracts and
never import the engine (the loop, the scheduler) or what composes it (the stub, the server, the
wiring). The loop imports no adapter and nothing that drives or composes it.

The provider adapter is a package of six modules, one concern each, and its `__init__` holds its
docstring alone, so no name of the package is reached through the package itself. Inside it the
adapter module sits on top: no other module of the package imports it.

Each name is reached through the module that defines it. Every `from rexhunter.<m> import x`, and
every attribute `x` read on an imported Rex module `<m>`, names a top-level definition of `<m>` (a
def, a class or an assignment there, never a name `<m>` itself imports), or a module of package
`<m>`. So a name that moved cannot come back through its old home, which still imports it. Patches
are left out: a patch names its target as a string, and it must target the binding the code reads,
which can be an imported name (`monkeypatch.setattr(server, "run_scheduler", ...)`). So is a dunder
such as `__file__`, which the import system sets on every module.

Each module's imports are read with `ast`, never by importing the module: every import counts, one
inside a function and a lazy one included, and `from rexhunter import x` counts as the module
`rexhunter.x`. A relative import would read as nothing, so one fails the test. The board modules and
the brain's are found by listing their packages, so a new one is checked with no edit here.
"""

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "src" / "rexhunter"
TESTS = Path(__file__).parent
BRAIN = SRC / "brain"
CONTRACTS = ("events", "errors", "decisions", "parking")
ADAPTERS = [*sorted((SRC / "board").rglob("*.py")), *sorted((SRC / "brain").rglob("*.py"))]
# The engine and what composes it: no adapter imports one.
ABOVE_THE_ADAPTERS = {"loop", "scheduler", "stub", "server", "wiring"}
# The adapters, what composes the loop and what drives it: the loop imports none.
OUTSIDE_THE_LOOP = {"brain", "board", "server", "stub", "wiring", "scheduler"}
# The brain's concerns, one module each.
CONCERNS = ("adapter", "boundary", "conversation", "presets", "provider", "sse")
# A name bound inside one of these belongs to it, not to the module around it.
OWN_SCOPES = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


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


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _module_name(path: Path) -> str:
    parts = path.relative_to(SRC.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


MODULES = {_module_name(path): path for path in SRC.rglob("*.py")}


def _import_targets(tree: ast.Module) -> Iterator[tuple[int, str, str, str]]:
    """Each name an import binds: its line, the dotted name imported, the local name bound, and
    the dotted name that local name refers to (`import a.b` binds `a`, which refers to `a`)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.partition(".")[0]
                local, target = (alias.asname, alias.name) if alias.asname else (top, top)
                yield node.lineno, alias.name, local, target
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"line {node.lineno} is a relative import"
            for alias in node.names:
                full = f"{node.module}.{alias.name}"
                yield node.lineno, full, alias.asname or alias.name, full


def _defined(module: str, cache: dict[str, set[str]]) -> set[str]:
    """The names `module` binds at its top level itself: a def, a class, an assignment target or a
    `type` alias, inside a top-level block too. A name it imports is not one of them."""
    if module not in cache:
        names: set[str] = set()

        def visit(node: ast.AST) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(child.name)
                elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                    names.add(child.id)
                elif not isinstance(child, OWN_SCOPES):
                    visit(child)

        visit(_tree(MODULES[module]))
        cache[module] = names
    return cache[module]


def _module_of(node: ast.expr, bound: dict[str, str]) -> str | None:
    """The Rex module an expression names through the file's imports, else None."""
    if isinstance(node, ast.Name):
        return bound.get(node.id)
    if isinstance(node, ast.Attribute) and (outer := _module_of(node.value, bound)):
        inner = f"{outer}.{node.attr}"
        return inner if inner in MODULES else None
    return None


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


def test_the_brain_is_a_package_of_six_concerns_with_no_re_export() -> None:
    assert not (SRC / "brain.py").exists()
    found = sorted(path.relative_to(BRAIN).as_posix() for path in BRAIN.rglob("*.py"))
    assert found == sorted(["__init__.py", *(f"{concern}.py" for concern in CONCERNS)])
    body = _tree(BRAIN / "__init__.py").body
    assert len(body) == 1, "brain/__init__.py holds its docstring alone"
    assert isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
    assert isinstance(body[0].value.value, str)


def test_inside_the_brain_nothing_imports_the_adapter() -> None:
    adapter = "rexhunter.brain.adapter"
    for path in sorted(BRAIN.rglob("*.py")):
        for line, full, *_ in _import_targets(_tree(path)):
            imports_it = full == adapter or full.startswith(f"{adapter}.")
            assert path.name == "adapter.py" or not imports_it, f"{path.name}:{line}"


def test_every_name_is_reached_through_the_module_that_defines_it() -> None:
    cache: dict[str, set[str]] = {}
    strays: list[str] = []
    for path in sorted(SRC.rglob("*.py")) + sorted(TESTS.rglob("*.py")):
        tree = _tree(path)
        where = path.relative_to(SRC.parent.parent).as_posix()
        bound: dict[str, str] = {}
        for line, full, local, target in _import_targets(tree):
            if full.partition(".")[0] != "rexhunter":
                continue
            module, _, name = full.rpartition(".")
            if target in MODULES:
                bound[local] = target
            elif module not in MODULES or name not in _defined(module, cache):
                strays.append(f"{where}:{line} imports {full}")
        for node in ast.walk(tree):
            # A dunder (`__file__`, `__path__`) is the module object's own, set by the import
            # system, so no module defines it.
            if not isinstance(node, ast.Attribute) or node.attr.startswith("__"):
                continue
            module = _module_of(node.value, bound)
            reached = f"{module}.{node.attr}"
            if module and reached not in MODULES and node.attr not in _defined(module, cache):
                strays.append(f"{where}:{node.lineno} reads {reached}")
    assert strays == []
