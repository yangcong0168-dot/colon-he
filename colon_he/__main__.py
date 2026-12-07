"""Analyze one transverse mouse colon H&E with the released acquisition-aware workflow."""

import argparse
import json
from pathlib import Path

from .release import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mpp",
        type=float,
        help="Known source micrometres per pixel if the image lacks calibration.",
    )
    parser.add_argument(
        "--assume-shan-scale",
        action="store_true",
        help="Generate a marked preview at 0.5 µm per pixel if calibration is missing.",
    )
    args = parser.parse_args()
    try:
        summary = analyze(
            args.image,
            args.out,
            mpp=args.mpp,
            fallback_mpp=0.5 if args.assume_shan_scale else None,
        )
    except (ValueError, RuntimeError, OSError) as err:
        parser.exit(2, f"Analysis stopped: {err}\n")
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
