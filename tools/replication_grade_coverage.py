"""Replay web grade eligibility on independent, already-scored IMPC
photographs.
"""

import argparse
import hashlib
import json
import math
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from audit_public_coverage import (
    ROOT,
    audit_case,
    camera,
    read_csv,
    summarize,
    write_csv,
)


def sha(path):
    """Hash a file's raw bytes for comparison with the study lock."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def index(rows):
    """Map observation IDs to rows and reject duplicate observations."""
    result = {r["observation_id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate image observation ID.")
    return result


def run(args):
    """Audit which independent images release an epithelial grade."""
    if args.out.exists():
        raise FileExistsError("Choose a new audit output directory.")
    original = json.loads(
        (args.study / "results.json").read_text(encoding="utf-8")
    )
    lock = json.loads(
        (args.study / "predictions_locked.json").read_text(encoding="utf-8")
    )
    deployed = json.loads(
        (ROOT / "weights/impc_injury.json").read_text(encoding="utf-8")
    )
    model_hash = sha(ROOT / "weights/impc_injury.json")
    freeze = json.loads(
        (ROOT / "weights/impc_freeze.json").read_text(encoding="utf-8")
    )
    if (
        model_hash != freeze["model_sha256"]
        or not deployed["release_eligible"]
    ):
        raise ValueError("Unexpected deployed grade model.")
    predictions_hash = (
        lock["predictions_sha256"]
        if args.cohort == "replication"
        else lock["sha256"]
    )
    if sha(args.study / "predictions.csv") != predictions_hash:
        raise ValueError("The previously locked predictions have changed.")
    rows = read_csv(args.study / "sections.csv")
    if args.cohort == "replication":
        if model_hash != lock["frozen_model_sha256"]:
            raise ValueError("Replication evaluated a different grade model.")
        baseline = original["frozen_model"]
        target_mae = baseline["mae_0_3"]
        target_agreement = baseline["rounded_accuracy"]
        ref_col, pred_col = "epithelium_reference", "prediction"
    else:
        protocol = json.loads(
            (args.study / "protocol.json").read_text(encoding="utf-8")
        )
        if (
            model_hash != protocol["frozen_model_sha256"]
            or sha(args.study / "protocol.json") != lock["protocol_sha256"]
        ):
            raise ValueError(
                "Expansion protocol or deployed comparator changed."
            )
        rows = [r for r in rows if r["split"] == "added_test"]
        baseline = original["added_test"]["frozen"]
        target_mae = baseline["single_section_mouse_macro_mae"]
        target_agreement = baseline["exact_rounded_grade_accuracy_mouse_macro"]
        ref_col, pred_col = "reference", "frozen"
    observed = index(rows)
    saved = index(read_csv(args.study / "predictions.csv"))
    files = index(read_csv(args.data / "files.csv"))
    pixels = index(read_csv(args.data / "pixel_audit.csv"))
    policy = camera.load_camera_policy()
    cv2.setNumThreads(1)

    def one(item):
        """Replay the public quality checks for one previously scored image."""
        case_id, record = item
        if saved[case_id][pred_col] != record[pred_col]:
            raise ValueError(
                "Scored prediction differs from the pre-outcome file."
            )
        file, audit = files[case_id], pixels[case_id]
        if (
            record["section"] != file["section"]
            or record["specimen_id"] != audit["specimen_id"]
        ):
            raise ValueError("Different specimen or section.")
        prediction = {
            "mouse_id": record["specimen_id"],
            "reference": record[ref_col],
            "prediction": record[pred_col],
        }
        return audit_case(args.data, file, audit, prediction, policy, True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        audited = list(pool.map(one, observed.items()))
    mice, report = summarize(audited)
    mae = "single_section_mouse_macro_mae"
    accuracy = "exact_rounded_grade_accuracy_mouse_macro"
    if not (
        math.isclose(report["all_scored"][mae], target_mae, abs_tol=1e-12)
        and math.isclose(
            report["all_scored"][accuracy], target_agreement, abs_tol=1e-12
        )
    ):
        raise ValueError(
            (
                "Full photo set does not reproduce the previously reported "
                "grade metrics."
            )
        )
    report.update(
        study=args.cohort,
        source="IMPC S-BIAD3147",
        published_scorer_sha256=model_hash,
        camera_policy_signature=policy["signature"],
        annotated_sections_sha256=sha(args.study / "sections.csv"),
        locked_predictions_sha256=predictions_hash,
        original_results_sha256=sha(args.study / "results.json"),
        pixel_audit_sha256=sha(args.data / "pixel_audit.csv"),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = args.out.parent / (".coverage-" + uuid.uuid4().hex)
    stage.mkdir()
    try:
        write_csv(stage / "sections.csv", audited)
        write_csv(stage / "mice.csv", mice)
        (stage / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        intact = report["all_scored"]
        released = report["grade_released_only"]
        reason_labels = {
            ("withheld_color_review"): (
                "a color cast with insufficient stable glass for correction"
            ),
            "withheld_partial_field": "an insufficient physical field of view",
            ("insufficient_stained_texture"): (
                "insufficient usable tissue texture"
            ),
            "model_not_release_eligible": "a model ineligible for release",
        }
        reason = ", ".join(
            f"{v} due to {reason_labels.get(k, k)}"
            for k, v in report["reasons"].items()
            if k != "released"
        )
        released_mae = f"{released[mae]:.3f}" if released else "—"
        released_agreement = f"{released[accuracy]:.1%}" if released else "—"
        reason_text = f"Images withheld: {reason}. " if reason else ""
        name = (
            "Replication on independent dates and litters"
            if args.cohort == "replication"
            else "Independent test set of the expansion study"
        )
        text = (
            f"# Web app epithelial injury grading — {name}\n\nWe applied the "
            "released software's image quality, color and physical "
            "field-of-view checks. The frozen model predicted scores for "
            f"{report['n_photos']} photographs from {report['n_mice']} mice. "
            f"The app displayed scores for {report['n_grades_released']} "
            f"images ({report['release_fraction']:.1%}). At least one image "
            f"received a score in {report['mice_with_any_released']} mice, "
            "and every image received a score in "
            f"{report['mice_with_all_released']} mice. A matching 200 µm "
            f"scale bar was available in {report['n_photo_scale_bar']} "
            f"images. The other {report['n_photo_fallback_requested']} used "
            "the app's default calibration path.\n\n| Images evaluated | "
            "Mouse-weighted MAE on the 0–3 scale | Mouse-weighted "
            "rounded-grade agreement |\n|---|---:|---:|\n| All images with a "
            f"reference score | {intact[mae]:.3f} | {intact[accuracy]:.1%} |\n"
            f"| Images graded by the app | {released_mae} | "
            f"{released_agreement} |\n\n{reason_text}The table averages "
            "within each mouse and weights each evaluable mouse equally. The "
            "graded subset depends on which images pass the checks. This "
            "study evaluated the epithelial injury subscore. Independent "
            "expert crypt masks were unavailable for a boundary comparison. "
            "[Image-level results](sections.csv) · [Grading coverage by "
            "mouse](mice.csv) · [Metrics and checksums](summary.json) · "
            "[Public image source](https://www.ebi.ac.uk/biostudies/bioimages/"
            "studies/S-BIAD3147)\n"
        )
        (stage / "README.md").write_text(text, encoding="utf-8")
        stage.rename(args.out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(
        args.out,
        report["n_grades_released"],
        report["n_photos"],
        released_mae,
        released_agreement,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("replication", "expansion"))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    run(parser.parse_args())
