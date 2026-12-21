"""The extraction never depends on the toy-data utilities: no module outside tcf_berw/solvers imports them
(the package __init__ only re-exports the subpackage for convenience)."""
import ast
import pathlib

PKG = pathlib.Path(__file__).resolve().parents[1] / "tcf_berw"


def _imports(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            yield mod
            yield from (f"{mod}.{a.name}" for a in node.names)


def test_core_does_not_import_solvers():
    bad = []
    for p in PKG.rglob("*.py"):
        rel = p.relative_to(PKG)
        if any(part.startswith(".") for part in rel.parts):      # editor/Jupyter copies, not package modules
            continue
        if rel.parts[0] in ("solvers", "tests") or rel == pathlib.Path("__init__.py"):
            continue
        for name in _imports(p):
            if "solvers" in name.split("."):
                bad.append(f"{rel}: {name}")
    assert not bad, "extraction modules import the toy-data utilities:\n" + "\n".join(bad)
