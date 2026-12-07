"""Record the prespecified acquisition decision from the completed paired
development study.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.camera import CRITERIA, VERSION, correction_qualified
from colon_he.glands import ROOT


def qualify(summary, weights, destination):
    """Record whether paired development Dice supports color correction."""
    evidence = json.loads(summary.read_text(encoding="utf-8"))
    macro = {
        condition: evidence["mouse_macro_measures"][condition][
            "gland_dice_manual_mucosa"
        ]
        for condition in ("original", "tinted", "white_balanced")
    }
    freeze = json.loads(
        (weights / "analysis_freeze.json").read_text(encoding="utf-8")
    )
    if (
        evidence["gland_sha256"] != freeze["files"]["weights/gland_unet.hdf5"]
        or evidence["mucosa_sha256"]
        != freeze["files"]["weights/mucosa_context.npz"]
    ):
        raise ValueError(
            "The stress study and the frozen segmentation weights differ."
        )
    names = ("gland_settings.json", "mucosa_model.json")
    fingerprints = {name: freeze["files"][f"weights/{name}"] for name in names}
    spec = {
        "version": VERSION,
        "criteria": CRITERIA,
        "reference_segmentation_settings_sha256": fingerprints,
        "development_crypt_dice_mouse_macro": macro,
        "development_mice": ["013", "077"],
        "evidence_sha256": hashlib.sha256(summary.read_bytes()).hexdigest(),
        "correction_qualified": correction_qualified(
            macro["tinted"], macro["white_balanced"]
        ),
    }
    with destination.open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(spec, indent=2, allow_nan=False) + "\n")
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "reports" / "camera_color_summary.json",
    )
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument(
        "--destination",
        type=Path,
        default=ROOT / "weights" / "camera_policy.json",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            qualify(args.summary, args.weights, args.destination), indent=2
        )
    )
