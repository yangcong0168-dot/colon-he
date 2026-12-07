"""Review mucosal extent after evaluation on 16 fixed IMPC photos."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ.update(
    dict.fromkeys(
        (
            "TF_NUM_INTRAOP_THREADS",
            "TF_NUM_INTEROP_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        ),
        "1",
    )
)

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he import analysis, camera, release
from colon_he.glands import ROOT
from colon_he.image_input import load_section
from colon_he.mucosa import load_mucosa_model, predict_mucosa
from fetch_shan import digest
from fetch_shan_cohort import write_csv


def main():
    """Measure how the extent check affects the 16 fixed IMPC photos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--sampling", required=True, type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    with args.sampling.open(encoding="utf-8-sig", newline="") as src:
        selected = list(csv.DictReader(src))
    if (
        len(selected) != 16
        or len({r["specimen_id"] for r in selected}) != 16
        or digest(args.sampling)
        != "32a90b8bb5b1f62a17b7ed682e9577d3894f49e582cc51d1c95dd0bbc2f9dbfc"
    ):
        raise ValueError("Use the frozen 16-case IMPC selection.")
    cv2.setNumThreads(1)
    mucosa_model = load_mucosa_model(args.weights / "mucosa_model.json")
    policy = camera.load_camera_policy(args.weights)
    rows = []
    for source in selected:
        path = args.data / source["image"]
        mpp = float(source["native_mpp"])
        pre = analysis.tissue_evidence(analysis._preview(path, mpp, None))
        row = {
            "specimen_id": source["specimen_id"],
            "observation_id": source["observation_id"],
            "tissue_precheck_passed": pre["sufficient"],
            "camera_decision": None,
            "partial_field": None,
            "stable_glass": None,
            "glass_fraction": None,
            "mucosa_frame_fraction": None,
            "extent_review_triggered": None,
        }
        if pre["sufficient"]:
            section = load_section(path, mpp)
            rgb, info = camera.prepare_segmentation_rgb(section.rgb, policy)
            disposition = analysis.grade_disposition(
                section.source_size,
                section.source_mpp_x,
                section.source_mpp_y,
                info["decision"],
            )
            mx, my = section.mpp_x, section.mpp_y
            mask = predict_mucosa(rgb, math.sqrt(mx * my), mucosa_model)
            h, w = mask.shape
            # These are precisely the inputs read by _check_extent; the guard
            # never reads a gland prediction.
            values = {
                "mask_size_px": [w, h],
                "mask_mpp_x": mx,
                "mask_mpp_y": my,
                "camera_color": info,
                "mucosa_area_mm2": int(np.count_nonzero(mask)) * mx * my / 1e6,
                "image_quality": disposition,
                "model_signature": "posthoc_extent_only",
                "measurement_status": "extent_check_only",
                "crypt_area_pct": None,
                "qc_flags": [],
            }
            release._check_extent(values)
            qc = values["structural_qc"]
            row.update(
                camera_decision=info["decision"],
                partial_field=disposition["partial_field"],
                stable_glass=info["stable_glass"],
                glass_fraction=info["glass_fraction"],
                mucosa_frame_fraction=qc["mucosa_frame_fraction"],
                extent_review_triggered=qc["review_triggered"],
            )
        rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "impc_area_posthoc_extent.csv", rows)
    summary = {
        "design": (
            "post-hoc, public-release extent check on the unpainted "
            "photos and actual release masks"
        ),
        "selection_sha256": digest(args.sampling),
        "release_version": release.VERSION,
        "release_criteria_sha256": release.SIGNATURE,
        "criteria": release.CRITERIA,
        "release_code_sha256": hashlib.sha256(
            (ROOT / "colon_he/release.py").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
        "selected": len(rows),
        "failed_tissue_precheck": sum(
            not r["tissue_precheck_passed"] for r in rows
        ),
        "extent_checked": sum(
            r["extent_review_triggered"] is not None for r in rows
        ),
        "extent_passed": sum(
            r["extent_review_triggered"] is False for r in rows
        ),
        "extent_review_triggered": sum(
            r["extent_review_triggered"] is True for r in rows
        ),
    }
    (args.out / "impc_area_posthoc_extent.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
