"""Packages may only import the packages listed here.

For example, a controller must not import the simulator: it would then stop
working outside Gazebo. This test reads the import lines of every file,
including those inside functions, and does not run the files.

If it fails, move the shared code to a package both sides may import (often
``core``). Only extend ``ALLOWED`` for a deliberate change of design, and
update the table in docs/1_overview.md.
"""

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

import robotlab

ROOT = Path(robotlab.__file__).parent
# Models of motion are for every algorithm, also for the filters.
ALGORITHM_IMPORTS = {"core", "sensors", "dynamics"}
ALLOWED: dict[str, set[str]] = {
    "core": set(),
    "sensors": {"core"},
    "dynamics": {"core"},
    "simulation": {"core", "sensors"},
    "estimation": ALGORITHM_IMPORTS,
    "control": ALGORITHM_IMPORTS,
    "perception": ALGORITHM_IMPORTS,
    "planning": ALGORITHM_IMPORTS,
    "rl": ALGORITHM_IMPORTS,
    # Scores runs against the simulator's true state.
    "evaluation": {"core", "control", "simulation"},
    "visualization": {"core", "sensors", "control", "simulation"},
    "testing": {
        "core",
        "sensors",
        "dynamics",
        "simulation",
        "estimation",
        "control",
        "evaluation",
        "experiments",
    },
    "experiments": {
        "core",
        "sensors",
        "dynamics",
        "simulation",
        "estimation",
        "control",
        "perception",
        "planning",
        "rl",
        "evaluation",
        "visualization",
        "testing",
    },
    "cli": {"simulation", "experiments", "testing"},
}


def imported_modules(
    source: str, package: tuple[str, ...]
) -> Iterator[tuple[int, str]]:
    """(line, full module name) of each import in a file of ``package``.

    ``from ..core import frames`` in ``robotlab.control`` gives
    ``robotlab.core.frames``.
    """
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            # One dot is the file's own package; each further dot is one up.
            base = package[: len(package) - node.level + 1] if node.level else ()
            parts = (*base, node.module) if node.module else base
            for alias in node.names:
                yield node.lineno, ".".join((*parts, alias.name))


def packages_imported(source: str, package: tuple[str, ...]) -> list[tuple[int, str]]:
    """(line, RobotLab package) of each import of another RobotLab package."""
    found = []
    for line, module in imported_modules(source, package):
        parts = module.split(".")
        if parts[0] == "robotlab" and len(parts) > 1 and parts[1] != package[1]:
            found.append((line, parts[1]))
    return found


def test_every_package_has_a_rule() -> None:
    packages = {path.parent.name for path in ROOT.glob("*/__init__.py")}
    assert packages == set(ALLOWED)


@pytest.mark.parametrize("name", sorted(ALLOWED))
def test_package_only_imports_what_it_may(name: str) -> None:
    wrong = []
    for path in sorted((ROOT / name).rglob("*.py")):
        relative = path.relative_to(ROOT)
        package = ("robotlab", *relative.parts[:-1])
        for line, imported in packages_imported(path.read_text(), package):
            if imported not in ALLOWED[name]:
                wrong.append(f"{relative}:{line} imports {imported}")
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize(
    "line",
    [
        "from ..simulation import battery",
        "from .. import simulation",
        "import robotlab.simulation.battery",
        "def f():\n    from ..simulation.battery import Battery",
    ],
)
def test_every_way_to_import_is_seen(line: str) -> None:
    found = packages_imported(line, ("robotlab", "control"))
    assert [package for _, package in found] == ["simulation"]
