"""Restore six IMPC development photos for camera and replication checks."""

import argparse
import csv
import hashlib
from pathlib import Path

from fetch_weights import fetch

MANIFEST = (
    Path(__file__).resolve().parents[1] / "manifests/impc_optical_pilots.csv"
)
MANIFEST_SHA256 = (
    "4732f9ac44e1ee32300f0c07e067ddd069dd7750f15177d39ca6e36af436a962"
)


def restore(root):
    """Verify the fixed pilot manifest, then fetch and check its six photos."""
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The pinned IMPC optical pilot manifest has changed.")
    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        fetch(root / row["image"], row["source_url"], row["sha256"])
    fetch(root / "pilot_sources.csv", MANIFEST.as_uri(), MANIFEST_SHA256)
    print(
        (
            f"Verified {len(rows)} original optical pilot photographs and "
            "their manifest."
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    restore(parser.parse_args().root)
