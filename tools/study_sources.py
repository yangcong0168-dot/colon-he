"""Check study source identity across the documented Python formatting pass."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISIONS = ROOT / "weights" / "reviewed_study_sources.json"


def matches_study_file(path, expected, actual):
    """Accept an exact digest or the reviewed revision of that Python file."""
    if expected == actual:
        return True
    if path.suffix != ".py":
        return False
    name = path.resolve().relative_to(ROOT).as_posix()
    records = json.loads(REVISIONS.read_text(encoding="utf-8"))
    return records["files"].get(name) == {
        "original_sha256": expected,
        "reviewed_sha256": actual,
    }
