"""Measure coverage and selective accuracy of public IMPC grades."""

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_impc import evaluate

from colon_he import analysis, camera, image_input
from colon_he.glands import ROOT


def read_csv(path):
    """Read the public test or quality-audit table into keyed rows."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    """Write section or animal coverage results with column names."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit_case(data, case, audit, prediction, policy, eligible):
    """Replay image sufficiency, color, and physical-field checks."""
    use_bar = bool(
        audit
        and audit["ruler_200um_match"] == "1"
        and audit["approx_um_per_px"]
    )
    mpp = float(audit["approx_um_per_px"]) if use_bar else None
    path = data / case["image"]
    row = {
        "sample_id": case["observation_id"],
        "mouse_id": case["specimen_id"],
        "section": case["section"],
        "calibrated_from_200um_bar": use_bar,
        "bar_mpp": mpp,
        "actual_scale_source": None,
        "short_side_um": None,
        "texture_fraction": None,
        "texture_cells": None,
        "camera_decision": None,
        "glass_fraction": None,
        "partial_field": None,
        "grade_released": False,
        "release_reason": None,
        "reference": float(prediction["reference"]),
        "prediction": float(prediction["prediction"]),
    }
    with path.open("rb") as f:
        actual_hash = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        actual_hash != case["sha256"]
        or (audit and actual_hash != audit["source_jpeg_sha256"])
        or prediction["mouse_id"] != case["specimen_id"]
    ):
        raise ValueError(
            f"Source or specimen mismatch for {case['observation_id']}."
        )
    try:
        evidence = analysis.preflight(path, mpp, fallback_mpp=0.5)
    except analysis.InsufficientImage:
        row["release_reason"] = "insufficient_stained_texture"
        return row
    except ValueError as err:
        raise ValueError(
            f"Unable to replay the canonical IMPC image input {path}: {err}"
        ) from err
    section = image_input.load_section(path, mpp, fallback_mpp=0.5)
    corrected, color = camera.prepare_segmentation_rgb(section.rgb, policy)
    del corrected
    decision = analysis.grade_disposition(
        section.source_size,
        section.source_mpp_x,
        section.source_mpp_y,
        color["decision"],
    )
    reason = decision["impc_withheld_reason"]
    if reason is None and not eligible:
        reason = "model_not_release_eligible"
    row.update(
        actual_scale_source=section.scale_source,
        short_side_um=decision["short_side_um"],
        texture_fraction=evidence["texture_fraction"],
        texture_cells=evidence["positive_grid_cells"],
        camera_decision=color["decision"],
        glass_fraction=color["glass_fraction"],
        partial_field=decision["partial_field"],
        grade_released=reason is None,
        release_reason=reason or "released",
    )
    return row


def model_metrics(rows):
    """Evaluate epithelial score errors and agreement for eligible rows."""
    if not rows:
        return None
    return evaluate(
        np.array([r["mouse_id"] for r in rows]),
        np.array([r["reference"] for r in rows]),
        np.array([r["prediction"] for r in rows]),
    )


def summarize(rows):
    """Compute mouse-level coverage and errors among released grades."""
    mice = []
    for mouse in sorted({r["mouse_id"] for r in rows}):
        sections = [r for r in rows if r["mouse_id"] == mouse]
        count = sum(r["grade_released"] for r in sections)
        mice.append(
            {
                "mouse_id": mouse,
                "n_sections": len(sections),
                "n_released": count,
                "any_released": count > 0,
                "all_released": count == len(sections),
            }
        )
    accepted = [r for r in rows if r["grade_released"]]
    return mice, {
        "n_photos": len(rows),
        "n_mice": len(mice),
        "n_grades_released": len(accepted),
        "release_fraction": len(accepted) / len(rows),
        "mice_with_any_released": sum(r["any_released"] for r in mice),
        "mice_with_all_released": sum(r["all_released"] for r in mice),
        "n_photo_scale_bar": sum(r["calibrated_from_200um_bar"] for r in rows),
        "n_photo_fallback_requested": sum(
            not r["calibrated_from_200um_bar"] for r in rows
        ),
        "reasons": dict(Counter(r["release_reason"] for r in rows)),
        "camera_decisions": dict(
            Counter(
                r["camera_decision"] or "preflight_abstained" for r in rows
            )
        ),
        "all_scored": model_metrics(rows),
        "grade_released_only": model_metrics(accepted),
    }


def main(args):
    """Join predicted grades to quality records and export coverage results."""
    if args.out.exists():
        raise ValueError("Choose a new public-coverage audit directory.")
    model_path = args.weights / "impc_injury.json"
    frozen = json.loads(
        (args.weights / "impc_freeze.json").read_text(encoding="utf-8")
    )
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if digest != frozen["model_sha256"]:
        raise ValueError(
            "The IMPC grade model differs from its frozen checksum."
        )
    model = json.loads(model_path.read_text(encoding="utf-8"))
    policy = camera.load_camera_policy(args.weights)
    predictions = read_csv(args.predictions)
    by_id = {r["sample_id"]: r for r in predictions}
    if not predictions or len(predictions) != len(by_id):
        raise ValueError(
            (
                "Expected one frozen prediction for each unique eligible "
                "observation."
            )
        )
    mice = {
        r["specimen_id"]
        for r in read_csv(args.data / "eligible_mice.csv")
        if r["split"] == "test"
    }
    cases = [
        r
        for r in read_csv(args.data / "files_test.csv")
        if r["specimen_id"] in mice
    ]
    if len(cases) != len(by_id) or {r["observation_id"] for r in cases} != set(
        by_id
    ):
        raise ValueError(
            (
                "Eligible IMPC photo inventory and official scored "
                "observations differ."
            )
        )
    audits = {
        r["observation_id"]: r
        for r in read_csv(args.data / "pixel_audit.csv")
        if r["split"] == "test"
    }

    def process(case):
        """Apply the release rules to one prespecified observation."""
        sample = case["observation_id"]
        return audit_case(
            args.data,
            case,
            audits.get(sample),
            by_id[sample],
            policy,
            model["release_eligible"],
        )

    cv2.setNumThreads(1)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for row in executor.map(process, cases):
            rows.append(row)
            if len(rows) % 40 == 0:
                print(
                    f"Audited {len(rows)}/{len(cases)} canonical photos",
                    flush=True,
                )
    mouse_rows, report = summarize(rows)
    report.update(
        quality_version=analysis.VERSION,
        quality_signature=analysis.QUALITY_SIGNATURE,
        camera_signature=policy["signature"],
        impc_model_sha256=digest,
        coverage_unit="canonical photo, with two photos per eligible specimen",
        scale_policy=(
            "matched printed 200 µm bar when available; otherwise "
            "embedded calibration or 0.5 µm/px fallback"
        ),
        metric_weighting=(
            "equal weight per mouse, averaging its available sections"
        ),
        original_metric_file=args.predictions.name,
        model_release_eligible=model["release_eligible"],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        write_csv(stage / "sections.csv", rows)
        write_csv(stage / "mice.csv", mouse_rows)
        (stage / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.rename(args.out)
    print(
        (
            f"Released grade on {report['n_grades_released']}/"
            f"{report['n_photos']} photos"
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=ROOT / "reports" / "impc_test_sections.csv",
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "reports" / "impc_public_coverage"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    main(parser.parse_args())
