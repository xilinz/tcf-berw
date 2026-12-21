"""Generate the public Python reference from exports and source docstrings.

Run python scripts/make_api_reference.py with --check to detect stale output.
"""
import argparse
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "tcf_berw"
OUT = ROOT / "docs" / "API_REFERENCE.md"
GROUPS = {
    "System and files": "System read_levels write_levels save_result load_K",
    "Extraction": "fit estimate prepare Problem solve quick_solve",
    "Calibration": "SeparableCalibration CalibrationData Calibration calibrate calibration_levels match_calibration",
    "Results and phase shifts": "Result FreeK delta_from_K",
    "Diagnostics and truncation": "cv_table plot_cv truncation_scan TruncationScan",
    "Warnings": "TCFBERWWarning ExtrapolationWarning",
}


def exports(folder):
    tree = ast.parse((folder / "__init__.py").read_text(encoding="utf-8"))
    names = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", None) == "__all__")
    sources = {a.name: folder / (n.module + ".py") for n in tree.body
               if isinstance(n, ast.ImportFrom) and n.module for a in n.names}
    return names, sources


def signature(node, constants):
    """Keep the public signature independent of source wrapping and return annotations."""
    for i, value in enumerate(node.args.defaults):
        if isinstance(value, ast.Name) and value.id in constants:
            node.args.defaults[i] = constants[value.id]
    return ast.unparse(node.args)


def describe(name, path, prefix):
    src = path.read_text(encoding="utf-8")
    body = ast.parse(src).body
    constants = {n.targets[0].id: n.value for n in body if isinstance(n, ast.Assign)
                 and isinstance(n.targets[0], ast.Name) and isinstance(n.value, (ast.Constant, ast.Tuple))}
    node = next(n for n in body if getattr(n, "name", None) == name)
    lines = [f"### `{prefix}{name}`", "", f"[Source](../{path.relative_to(ROOT).as_posix()})", ""]
    if isinstance(node, ast.ClassDef) and name in {
            "System", "CalibrationData", "SeparableCalibration", "Local", "Nonlocal", "PereyBuck", "Separable"}:
        fields = [n for n in node.body if isinstance(n, ast.AnnAssign)]
        args = [n.target.id + ("=" + ast.unparse(n.value) if n.value else "") for n in fields]
        lines.extend(["```text", f"{prefix}{name}({', '.join(args)})", "```", ""])
    if isinstance(node, ast.FunctionDef):
        lines.extend(["```text", f"{prefix}{name}({signature(node, constants)})", "```", ""])
    doc = ast.get_docstring(node)
    if doc:
        lines.extend(["```text", doc, "```", ""])
    if isinstance(node, ast.ClassDef):
        for method in node.body:
            if not isinstance(method, ast.FunctionDef) or method.name.startswith("_"):
                continue
            args = signature(method, constants).removeprefix("self, ").removeprefix("cls, ")
            if args in ("self", "cls"):
                args = ""
            prop = any(getattr(d, "id", "") == "property" for d in method.decorator_list)
            suffix = "" if prop else f"({args})"
            lines.extend([f"- `{name}.{method.name}{suffix}`"])
            if ast.get_docstring(method):
                lines.append("  " + " ".join(ast.get_docstring(method).split()))
        lines.append("")
    return lines


def build():
    public, source = exports(PKG)
    solver_names, solver_source = exports(PKG / "solvers")
    groups = {title: names.split() for title, names in GROUPS.items()}
    if set(public) != {"solvers"}.union(*groups.values()):
        raise ValueError("Assign each public export to a documentation section")
    groups["Test interactions and solvers"] = solver_names
    lines = ["# Python API reference", "",
             "Examples use `import tcf_berw as tb`. The high-level interface accepts MeV and returns",
             "phase shifts in degrees. Check the units for lower-level calibration and solver inputs.",
             "See the [user guide](USER_GUIDE.md) for workflows and [validation](VALIDATION.md) for accuracy.", ""]
    for title in groups:
        lines.append(f"- [{title}](#{title.lower().replace(' ', '-')})")
    lines.extend(["- [Command line and environment](#command-line-and-environment)", ""])
    for title, names in groups.items():
        lines.extend([f"## {title}", ""])
        for name in names:
            if name == "E2_MEV_FM":
                lines.extend(["### `tb.solvers.E2_MEV_FM`", "", "Coulomb coupling in MeV fm.", ""])
                continue
            solver = name in solver_names
            path = (solver_source if solver else source)[name]
            lines.extend(describe(name, path, "tb.solvers." if solver else "tb."))
    lines.extend(["## Command line and environment", "",
                  "Run `tcf-berw fit --help` and `python -m tcf_berw.solvers --help` for all options.",
                  "Set `TCF_BERW_POLE_CACHE` to select the [cache directory](USER_GUIDE.md#caches).",
                  "Set `TCF_BERW_ADVICE=0` to suppress cost estimates and progress messages."])
    return "\n".join(line.rstrip() for line in "\n".join(lines).splitlines()).rstrip() + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = build()
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            raise SystemExit("Regenerate docs/API_REFERENCE.md with scripts/make_api_reference.py")
        print("Public API reference is current.")
    else:
        OUT.write_text(text, encoding="utf-8")
