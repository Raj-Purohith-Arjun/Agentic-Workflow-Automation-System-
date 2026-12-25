"""Every third-party import must be declared, and nothing unused may be."""

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# distribution name -> import name, where they differ
IMPORT_NAMES = {
    "pydantic-settings": "pydantic_settings",
    "python-dotenv": "dotenv",
    "pytest-mock": "pytest_mock",
    "pytest-httpx": "pytest_httpx",
}
# pytest plugins are used through fixtures, not imports
PLUGINS = {"pytest_mock", "pytest_httpx"}


def _declared() -> set[str]:
    names = set()
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name = re.split(r"[<>=!~\[]", line)[0].strip().lower()
            names.add(IMPORT_NAMES.get(name, name))
    return names


def _imported() -> set[str]:
    files = [ROOT / "main.py", *(ROOT / "agentic_workflow").rglob("*.py"), *(ROOT / "tests").glob("*.py")]
    found = set()
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                found.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    local = {"agentic_workflow", "main", "tests"}
    return found - set(sys.stdlib_module_names) - local


def test_every_import_is_declared():
    assert _imported() - _declared() == set()


def test_plugins_used_by_tests_are_declared():
    assert PLUGINS <= _declared()


def test_no_unused_requirements():
    assert _declared() - _imported() - PLUGINS == set()
