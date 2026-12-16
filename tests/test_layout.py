"""Active code never imports archived code (roadmap D-022)."""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ACTIVE = ("src", "scripts", "tests")


def legacy_imports(source: str) -> list[str]:
    names = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append(node.module)
    return [n for n in names if n == "legacy" or n.startswith("legacy.")]


class Layout(unittest.TestCase):
    def test_detects_legacy_imports(self):
        source = "import legacy.v2.draft_eval\nfrom legacy.collector import collect_drafts\nfrom src import dataset\nimport legacyish\n"
        self.assertEqual(legacy_imports(source), ["legacy.v2.draft_eval", "legacy.collector"])

    def test_active_code_does_not_import_legacy(self):
        files = [f for d in ACTIVE for f in (REPO / d).rglob("*.py")]
        self.assertTrue(files)
        offenders = {str(f.relative_to(REPO)): hits for f in files
                     if (hits := legacy_imports(f.read_text(encoding="utf-8")))}
        self.assertEqual(offenders, {}, "src/, scripts/ and tests/ must not import legacy/")


if __name__ == "__main__":
    unittest.main()
