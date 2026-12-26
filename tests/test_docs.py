from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs" / "architecture"
LINK = re.compile(r"\]\(([^)\s]+)\)")
MERMAID = re.compile(r"```mermaid\n(.*?)```", re.S)
START, END = "<!-- diagram-index:start -->", "<!-- diagram-index:end -->"


def anchors(md: Path) -> set[str]:
    """GitHub's heading anchors: lowercase, punctuation dropped, spaces to hyphens, repeats numbered."""
    out, seen, fenced = set(), {}, False
    for line in md.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            fenced = not fenced
        m = None if fenced else re.match(r"^#{1,6}\s+(.*)$", line)
        if not m:
            continue
        s = slug(m.group(1))
        n = seen.get(s, 0)
        seen[s] = n + 1
        out.add(s if n == 0 else f"{s}-{n}")
    return out


def slug(heading: str) -> str:
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).replace("`", "").strip().lower()
    return "".join(ch for ch in text if ch.isalnum() or ch in " -_").replace(" ", "-")


def diagram_index() -> str:
    rows = ["| Document | Section | Diagram |", "|---|---|---|"]
    for md in sorted(DOCS.glob("*.md")):
        lines = md.read_text(encoding="utf-8").splitlines()
        title = heading = ""
        fenced = False
        for k, line in enumerate(lines):
            if line.startswith("```"):
                if not fenced and line.strip() == "```mermaid":
                    kind = lines[k + 1].split()[0]
                    rows.append(f"| [{title}]({md.name}) | [{heading}]({md.name}#{slug(heading)}) | {kind} |")
                fenced = not fenced
                continue
            m = None if fenced else re.match(r"^(#{1,6})\s+(.*)$", line)
            if m:
                heading = m.group(2)
                title = heading if len(m.group(1)) == 1 else title
    return "\n".join(rows)


def readme_index() -> str:
    text = (DOCS / "README.md").read_text(encoding="utf-8")
    return text.split(START)[1].split(END)[0].strip()


def problems(md: Path) -> list[str]:
    text = md.read_text(encoding="utf-8")
    out = [f"{md.name}: dash {ch!r}" for ch in ("\u2013", "\u2014") if ch in text]
    for link in LINK.findall(MERMAID.sub("", text)):
        if link.startswith(("http://", "https://", "mailto:")):
            continue
        path, _, frag = link.partition("#")
        target = (md.parent / path).resolve() if path else md
        if not target.exists():
            out.append(f"{md.name}: missing {link}")
        elif frag.startswith("L") and frag[1:].split("-L")[0].isdigit():
            lines = len(target.read_text(encoding="utf-8", errors="replace").splitlines())
            if any(int(n) > lines for n in frag[1:].split("-L")):
                out.append(f"{md.name}: line past the end in {link}")
        elif frag and target.suffix == ".md" and frag not in anchors(target):
            out.append(f"{md.name}: no heading for {link}")
    for block in MERMAID.findall(text):
        for bad in (";", "\\n", ":::", "classDef", "click "):
            if bad in block:
                out.append(f"{md.name}: mermaid block holds {bad!r}")
    return out


class ArchitectureDocs(unittest.TestCase):
    def test_the_anchor_rule_matches_github(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp) / "a.md"
            md.write_text("# 1. What it is\n```\n# not a heading\n```\n## Shared `L` and residual `R`\n### C4. The export (D3.7)\n## Notes\n## Notes\n",
                          encoding="utf-8")
            self.assertEqual(anchors(md), {"1-what-it-is", "shared-l-and-residual-r", "c4-the-export-d37", "notes", "notes-1"})

    def test_links_anchors_and_diagrams_hold(self):
        files = sorted(DOCS.glob("*.md"))
        self.assertGreaterEqual(len(files), 9)
        found = [p for f in files for p in problems(f)]
        self.assertEqual(found, [])

    def test_the_overview_lists_every_diagram(self):
        self.assertEqual(readme_index(), diagram_index(), "rerun python -m tests.test_docs --index")

    def test_every_component_document_is_reachable_from_the_overview(self):
        readme = (DOCS / "README.md").read_text(encoding="utf-8")
        for f in DOCS.glob("0*.md"):
            self.assertIn(f"]({f.name}", readme, f"{f.name} is not linked from README.md")


if __name__ == "__main__":
    import sys
    if "--index" in sys.argv:
        path = DOCS / "README.md"
        text = path.read_text(encoding="utf-8")
        head, rest = text.split(START)
        path.write_text(f"{head}{START}\n{diagram_index()}\n{END}{rest.split(END)[1]}", encoding="utf-8")
    else:
        unittest.main()
