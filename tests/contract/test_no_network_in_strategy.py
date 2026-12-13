"""Contract: strategy package must not import network / UI stacks."""

from __future__ import annotations

import ast
from pathlib import Path

FORBIDDEN = frozenset(
    {
        "yfinance",
        "finvizfinance",
        "requests",
        "streamlit",
        "urllib",
        "httpx",
        "aiohttp",
    }
)


def _iter_python_files(root: Path):
    if not root.exists():
        return
    for path in root.rglob("*.py"):
        yield path


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_strategy_package_has_no_forbidden_network_imports() -> None:
    strategy_root = Path(__file__).resolve().parents[2] / "strategy"
    offenders = []
    for path in _iter_python_files(strategy_root):
        imported = _imported_modules(path)
        bad = imported & FORBIDDEN
        if bad:
            offenders.append(
                f"{path.relative_to(strategy_root.parent)}: {sorted(bad)}"
            )
    assert offenders == [], "strategy/ must not import network stacks:\n" + "\n".join(
        offenders
    )
