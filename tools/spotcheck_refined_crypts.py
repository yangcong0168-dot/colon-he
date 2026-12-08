"""Draw, run and summarize a mouse-stratified spot check of public Shan H&E."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SEED = 20261207
GROUPS = ("DSS", "naive")


def read_csv(path):
    """Read one of the frozen source tables."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def json_file(path, value):
    """Write an indented machine-readable record."""
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def draw(data, out):
    """Sample one section per eligible mouse without looking at predictions."""
    labels = {
        row["mouse_id"]: row
        for split in ("train", "val", "test")
        for row in read_csv(data / f"figure9_labels_{split}.csv")
    }
    inventory = read_csv(data / "cohort_manifest.csv")
    manual = {row["sample_id"] for row in read_csv(data / "manifest.csv")}
    rng = random.Random(SEED)
    cases = []
    for group in GROUPS:
        for mouse, label in sorted(labels.items()):
            number = mouse.rsplit("-", 1)[1]
            if number in {"002", "083"} or label["group_figure9b"] != group:
                continue
            if group == "DSS" and label["relative_band"] != "higher":
                continue
            pool = sorted(
                (
                    r
                    for r in inventory
                    if r["mouse_id"] == mouse and not r["duplicate_of"]
                ),
                key=lambda r: r["sample_id"],
            )
            if not pool:
                continue
            pick = rng.choice(pool)
            cases.append(
                {
                    "group": group,
                    "mouse": number,
                    "sample": pick["sample_id"],
                    "image": pick["image"],
                    "source_member": pick["source_member"],
                    "sha256": pick["image_sha256"],
                    "mpp": [float(pick[k]) for k in ("mpp_x", "mpp_y")],
                    "mouse_epithelial_z": float(label["epithelial_change_z"]),
                    "expert_crypt_contours": pick["sample_id"] in manual,
                    "pool": [r["sample_id"] for r in pool],
                }
            )
    if [sum(c["group"] == g for c in cases) for g in GROUPS] != [5, 5]:
        raise ValueError("The two frozen five-mouse strata changed.")
    record = {
        "seed": SEED,
        "method": "One uniform draw from sorted unique sections per mouse.",
        "criteria": (
            "DSS alone and higher source epithelial-change band, or naive; "
            "exclude reference mice 002 and 083 in full."
        ),
        "cases": cases,
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "draw.json"
    if path.exists():
        if json.loads(path.read_bytes()) != record:
            raise ValueError("An incompatible draw already exists.")
    else:
        json_file(path, record)


def run(data, out, group):
    """Analyze the exact locked sections through the public upload backend."""
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    import cv2
    from colon_he.release import analyze

    cv2.setNumThreads(1)
    cases = json.loads((out / "draw.json").read_bytes())["cases"]
    for case in cases:
        if group and case["group"] != group:
            continue
        source = data / case["image"]
        with source.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != case["sha256"]
            ):
                raise ValueError(f"Source image changed: {source}")
        target = out / "sections" / case["sample"]
        summary = target / "summary.json"
        if not summary.is_file():
            print("Analyzing", case["sample"], flush=True)
            analyze(
                source,
                target,
                mpp=case["mpp"],
                display_name=case["sample"] + ".png",
            )
        result = json.loads(summary.read_bytes())
        if (
            result.get("crypt_method") != "dss-refined"
            or result["input_sha256"] != case["sha256"]
        ):
            raise ValueError(f"Unexpected model or image in {summary}")
        print(
            case["sample"],
            result["measurement_status"],
            result["crypt_area_pct"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("draw", "run"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--group", choices=GROUPS)
    args = parser.parse_args()
    if args.phase == "draw":
        draw(args.data, args.out)
    else:
        run(args.data, args.out, args.group)
