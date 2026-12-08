"""Check documentation coverage for code shipped with the class project."""

import ast
import hashlib
import json
from pathlib import Path
import unittest

from tools.study_sources import matches_study_file, study_source_path

ROOT = Path(__file__).resolve().parents[1]


class PythonDocumentation(unittest.TestCase):
    """Keep new helpers and nested callbacks in the documentation check."""

    def test_all_functions_and_classes_have_docstrings(self):
        """Report every undocumented definition with its source location."""
        files = list(ROOT.glob("*.py"))
        for name in ("colon_he", "tools", "tests"):
            files.extend((ROOT / name).rglob("*.py"))
        kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        missing = []
        for file in sorted(files):
            tree = ast.parse(file.read_text(encoding="utf-8"), filename=file)
            for node in ast.walk(tree):
                if isinstance(node, kinds) and not ast.get_docstring(node):
                    missing.append(
                        f"{file.relative_to(ROOT)}:{node.lineno} {node.name}"
                    )
        self.assertFalse(missing, "\n".join(missing))

    def test_reviewed_sources_match_only_their_listed_revision(self):
        """Reject changed code and attempts to substitute a model digest."""
        manifest = ROOT / "weights" / "reviewed_study_sources.json"
        files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        for name, record in files.items():
            path = ROOT / name
            original = record["original_sha256"]
            content = (
                study_source_path(path).read_bytes().replace(b"\r\n", b"\n")
            )
            actual = hashlib.sha256(content).hexdigest()
            with self.subTest(source=name):
                self.assertEqual(actual, record["reviewed_sha256"])
                self.assertTrue(matches_study_file(path, original, actual))
                self.assertFalse(matches_study_file(path, original, "edited"))
                self.assertFalse(matches_study_file(path, "other", actual))
                self.assertFalse(
                    matches_study_file(
                        path.with_suffix(".npz"), original, actual
                    )
                )
