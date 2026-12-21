"""Check local links, section anchors and generated API formatting."""
import re
import runpy
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def prose(path):
    """The guides use inline links and fenced code examples."""
    fenced = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced:
            yield number, line


def headings(path):
    anchors = set()
    for _, line in prose(path):
        if re.match(r"^#{1,6} ", line):
            title = line.lstrip("# ").strip().lower()
            stem = re.sub(r"[^\w -]", "", title).replace(" ", "-")
            anchor = stem
            n = 0
            while anchor in anchors:
                n += 1
                anchor = f"{stem}-{n}"
            anchors.add(anchor)
    return anchors


def test_local_documentation_links():
    errors = []
    for folder in (ROOT, ROOT / "docs", ROOT / "data", ROOT / "reproduce_paper"):
        for page in folder.glob("*.md"):
            for number, line in prose(page):
                for href in re.findall(r"\]\(([^)\s]+)\)", line):
                    url = urlsplit(href)
                    if url.scheme or url.netloc:
                        continue
                    target = page.parent / unquote(url.path) if url.path else page
                    if target.is_dir() and url.fragment:
                        target = target / "README.md"
                    if not target.exists() or (url.fragment and target.suffix == ".md"
                                               and unquote(url.fragment) not in headings(target)):
                        errors.append(f"{page.relative_to(ROOT)}:{number} -> {href}")
    assert not errors, "\n".join(errors)


def test_api_preserves_aligned_blocks():
    generator = runpy.run_path(str(ROOT / "scripts" / "make_api_reference.py"))
    block = "Columns\n  energy       " + "value " * 16 + "units\n               continuation"
    assert generator["documentation"](block) == ["```text", *block.splitlines(), "```", ""]
