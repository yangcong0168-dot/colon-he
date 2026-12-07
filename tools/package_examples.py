"""Copy the two attributed CC BY demonstration images and their public
inference outputs.
"""

import argparse
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "impc_ring.jpg",
    "source.json",
    "analysis/summary.json",
    "analysis/overlay.png",
    "analysis/crypt_components.csv",
    "analysis/crypt_mask.png",
    "analysis/mucosa_mask.png",
)


def package(local, out):
    """Copy both published IMPC cases and their measured outputs for
    release.
    """
    for source, folder in (
        ("IMPC_example", "impc_ring"),
        ("IMPC_low_example", "impc_low"),
    ):
        root = local / source
        attribution = json.loads(
            (root / "source.json").read_text(encoding="utf-8")
        )
        if "CC BY 4.0" not in attribution["attribution"] or not attribution[
            "source_url"
        ].startswith("https://ftp.ebi.ac.uk/"):
            raise ValueError(
                "The image requires source and license attribution."
            )
        for relative in FILES:
            target = out / folder / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("local", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "examples")
    args = p.parse_args()
    package(args.local, args.out)
