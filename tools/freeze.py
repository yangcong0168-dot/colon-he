"""
Record and verify immutable hashes for the Shan study before accessing
its test labels.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

if __package__:
    from .study_sources import matches_study_file, study_source_path
else:
    from study_sources import matches_study_file, study_source_path

ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "weights/gland_settings.json",
    "weights/gland_unet.hdf5",
    "weights/mucosa_model.json",
    "weights/mucosa_context.npz",
    "weights/injury.json",
    "weights/grade_baseline.json",
    "weights/mobilenet_v3_small_imagenet.h5",
    "weights/crypt_challenger.json",
)
METHODS = (
    "PROTOCOL.md",
    "CRYPT_CHALLENGER.md",
    "colon_he/glands.py",
    "colon_he/mucosa.py",
    "colon_he/mucosa_context.py",
    "colon_he/crypt_challenger.py",
    "colon_he/severity.py",
    "colon_he/transfer.py",
    "colon_he/image_input.py",
    "tools/train_grade.py",
    "tools/crypt_validation.py",
    "tools/evaluate_coverage.py",
    "colon_he/pipeline.py",
    "colon_he/statistics.py",
)


def sha(path):
    """
    Hash source text with normalized newlines and other files as raw
    bytes.
    """
    if path.suffix in {".md", ".py"}:
        return hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(verify, inventory, exact=False):
    """Record a new study freeze or verify an existing freeze against disk."""
    dest = ROOT / "weights/analysis_freeze.json"
    if verify:
        saved = json.loads(dest.read_text(encoding="utf-8"))
        changed = []
        for name, original in saved["files"].items():
            path = ROOT / name
            current = sha(study_source_path(path))
            if current != original and (
                exact or not matches_study_file(path, original, current)
            ):
                changed.append(name)
        if changed:
            raise ValueError(f"Files differ from the final release: {changed}")
        if inventory and sha(inventory) != saved["cohort_manifest_sha256"]:
            raise ValueError("Cohort manifest has changed.")
        return
    if not inventory or dest.exists():
        raise ValueError(
            "Specify the cohort manifest and use an unfrozen output location."
        )
    challenger = json.loads((ROOT / MODELS[-1]).read_text())
    all_files = (*MODELS, *METHODS, "weights/" + challenger["weights"])
    hashes = {name: sha(study_source_path(ROOT / name)) for name in all_files}
    record = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "cohort_manifest_sha256": sha(inventory),
        "files": hashes,
        "hash_convention": (
            "SHA-256; Python and Markdown line endings canonicalized to "
            "LF, all other files as stored."
        ),
        "endpoint": (
            "Shan cross-section segmentation and relative epithelial injury"
        ),
        "heldout_segmentation": ["079", "083"],
        "heldout_injury": ["010", "017", "075", "079", "083"],
    }
    with dest.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--exact",
        action="store_true",
        help="Require the original study source bytes when verifying.",
    )
    p.add_argument("--inventory", type=Path)
    a = p.parse_args()
    run(a.verify, a.inventory, a.exact)
