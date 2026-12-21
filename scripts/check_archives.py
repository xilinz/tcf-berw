"""Check a wheel and source archive against a release checkout.

Run python scripts/check_archives.py path/to/package.whl path/to/package.tar.gz.
"""
from pathlib import Path
import sys
import tarfile
import zipfile

root = Path(__file__).resolve().parents[1]


def check(entries, paths):
    for path in paths:
        name = path.relative_to(root).as_posix()
        if entries.get(name) != path.read_bytes():
            raise ValueError(f"Missing or inconsistent file {name}")


if __name__ == "__main__":
    wheel, source = sys.argv[1:]
    with zipfile.ZipFile(wheel) as z:
        wh = {k: z.read(k) for k in z.namelist()}
    with tarfile.open(source) as z:
        sd = {f.name.split("/", 1)[1]: z.extractfile(f).read() for f in z if f.isfile()}
    package = [p for p in (root / "tcf_berw").rglob("*") if p.suffix in {".py", ".npz"}]
    check(wh, package)
    check(sd, package)
    if any(s.startswith(("reproduce_paper/", "data/", "tests/")) for s in wh):
        raise ValueError("Unexpected benchmark materials in wheel")
    for folder in ("data", "reproduce_paper", "docs", "examples", "scripts", "tests"):
        check(sd, (p for p in (root / folder).rglob("*")
                   if p.is_file() and "output" not in p.parts and "__pycache__" not in p.parts
                   and not any(s.startswith(".") for s in p.relative_to(root).parts)
                   and p.suffix in {".py", ".md", ".csv", ".npz", ".json"}))
    print("Package code, pole sets, source data, documentation and tests verified.")
