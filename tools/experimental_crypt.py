"""Measure crypt area in one calibrated mouse colon H&E photograph."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import uuid

os.environ.update(
    {
        "TF_NUM_INTRAOP_THREADS": "2",
        "TF_NUM_INTEROP_THREADS": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PIL import Image
from colon_he import analysis, camera
from colon_he.glands import ROOT
from colon_he.image_input import load_section
from colon_he.mucosa import load_mucosa_model, predict_mucosa
from colon_he.outlines import outline_overlay


class CalibrationRequired(ValueError):
    """
    Microscope calibration is required before this experimental
    measurement.
    """


def calibrated_section(path, mpp):
    """Read one section with confirmed physical pixel size for measurement."""
    try:
        section = load_section(path, mpp, fallback_mpp=None)
    except ValueError as exc:
        if "No microscope pixel scale found" in str(exc):
            raise CalibrationRequired(
                (
                    "Supply the microscope calibration in µm per native "
                    "image pixel."
                )
            ) from exc
        raise
    if mpp is None and section.scale_source not in {"OpenSlide", "OME"}:
        raise CalibrationRequired(
            (
                "Confirm the microscope calibration with --mpp. Generic "
                "image density alone is insufficient."
            )
        )
    return section


def sha256(path):
    """Compute the input file's SHA-256 digest for provenance."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def estimate(path, mpp, provenance, model="dss-refined"):
    """Predict crypts and mucosa and record quality-reviewed measurements."""
    if model not in {"independent", "dss-refined"}:
        raise ValueError("Unknown crypt model.")
    refined = model == "dss-refined"
    section = calibrated_section(path, mpp)
    pitch = math.sqrt(section.mpp_x * section.mpp_y)
    sufficient = analysis.tissue_evidence(analysis._preview(path, mpp, None))[
        "sufficient"
    ]
    policy = camera.load_camera_policy()
    _, info = camera.prepare_segmentation_rgb(section.rgb, policy)
    white = np.asarray(info["bright_glass_rgb"], dtype=float)
    eligible = info["glass_fraction"] >= 0.05 and np.min(white) >= 100
    white_balance = eligible and not refined
    gains = 255 / white if white_balance else np.ones(3)
    model_rgb = (
        camera.scale_color(section.rgb, gains)
        if white_balance
        else section.rgb
    )
    partial = analysis.grade_disposition(
        section.source_size,
        section.source_mpp_x,
        section.source_mpp_y,
        info["decision"],
    )["partial_field"]
    mucosa = predict_mucosa(model_rgb, pitch, load_mucosa_model())
    mucosa_pixels = int(np.count_nonzero(mucosa))
    crypt = np.zeros_like(mucosa, dtype=bool)
    if mucosa_pixels:
        if refined:
            from colon_he.crypt_residual import segment_crypts

            crypt = segment_crypts(model_rgb, pitch, mucosa)
        else:
            # Reproduce the archived independent-model study only.
            from colon_he.crypt_challenger import (
                crypt_challenger_scores,
                load_crypt_challenger_model,
            )

            scores = crypt_challenger_scores(
                model_rgb, load_crypt_challenger_model(), pitch
            )
            crypt = (scores > 127) & mucosa
    crypt_pixels = int(np.count_nonzero(crypt))
    area_fraction = crypt_pixels / mucosa_pixels if mucosa_pixels else None
    frame_fraction = mucosa_pixels / mucosa.size
    extent = (
        not partial
        and info["stable_glass"]
        and frame_fraction >= 0.95
        and info["glass_fraction"] >= 0.05
        and frame_fraction + info["glass_fraction"] > 1.05 + 1e-12
    )
    flags = [
        (not sufficient, "insufficient_tissue"),
        (partial, "partial_field"),
        (not eligible or (refined and info["strong_cast"]), "review_color"),
        (not mucosa_pixels, "missing_mucosa"),
        (extent, "review_mucosa_extent"),
        (mucosa_pixels and not crypt_pixels, "review_no_detected_crypts"),
    ]
    reasons = [reason for present, reason in flags if present]
    model_files = (
        ["gland_unet.hdf5", "crypt_residual.json", "crypt_residual.npz"]
        if refined
        else ["crypt_challenger.json", "crypt_challenger.npz"]
    )
    summary = {
        "research_schema": (
            "dss_crypt_refinement_v1"
            if refined
            else "independent_crypt_whitepoint_v1"
        ),
        "crypt_method": model,
        "research_use_only": True,
        "default_experiment_statistics_eligible": False,
        "external_manual_mask_validation": False,
        "interpretation": (
            "The residual U-Net estimates visible crypt area in predicted "
            "mucosa. The public examples share the base model's source "
            "archive. Accuracy in new DSS cohorts requires independent "
            "crypt and mucosa outlines."
            if refined
            else "Exploratory area fraction. The external IMPC cohort has no "
            "manual crypt or mucosa outlines."
        ),
        "source": {
            "image_name": path.name,
            "sha256": sha256(path),
            **provenance,
        },
        "grid": {
            "native_size_wh": section.source_size,
            "native_mpp_xy": [section.source_mpp_x, section.source_mpp_y],
            "scale_source": section.scale_source,
            "mask_size_wh": [mucosa.shape[1], mucosa.shape[0]],
            "mask_mpp_xy": [section.mpp_x, section.mpp_y],
        },
        "whitepoint": {
            "action": (
                "native_rgb"
                if refined
                else "whitepoint"
                if eligible
                else "review_whitepoint"
            ),
            "glass_fraction": info["glass_fraction"],
            "glass_rgb": white.tolist(),
            "gains_rgb": gains.tolist(),
        },
        "measurement": {
            "status": "review" if reasons else "available",
            "review_reasons": reasons,
            "crypt_pixels": crypt_pixels,
            "mucosa_pixels": mucosa_pixels,
            "mucosa_frame_fraction": frame_fraction,
            "raw_fraction": area_fraction,
            "research_fraction_after_qc": None if reasons else area_fraction,
        },
        "models": {
            name: sha256(ROOT / "weights" / name)
            for name in (
                *model_files,
                "mucosa_model.json",
                "mucosa_context.npz",
                "camera_policy.json",
            )
        },
        "mask_values": {
            "0": "outside predicted mucosa",
            "128": "predicted mucosa outside crypts",
            "255": "predicted crypt within predicted mucosa",
        },
        "overlay_key": {
            "cyan": "crypt boundaries",
            "gold": "mucosa boundaries",
        },
    }
    if refined:
        summary["refinement_code_sha256"] = sha256(
            ROOT / "colon_he" / "crypt_residual.py"
        )
        summary["refinement"] = {
            "method": "Atrophy-focused residual U-Net",
            "training_record": json.loads(
                (ROOT / "weights/crypt_residual.json").read_text("utf-8")
            ),
        }
    return section.rgb, mucosa, crypt, summary


def empty_directory_identity(out):
    """Identify an existing empty output directory so it can be rechecked."""
    if not out.exists():
        return None
    if out.is_symlink() or not out.is_dir() or any(out.iterdir()):
        raise ValueError(
            "Choose a new or empty experimental output directory."
        )
    stat = out.stat()
    return stat.st_dev, stat.st_ino


def write_outputs(out, original, mucosa, crypt, summary, initial_directory):
    """Stage and publish the research mask, overlay, and measurement JSON."""
    mask = np.zeros(mucosa.shape, np.uint8)
    mask[mucosa] = 128
    mask[crypt] = 255
    overlay = outline_overlay(original, mucosa, crypt)
    out.parent.mkdir(parents=True, exist_ok=True)
    # A normal sibling directory inherits the destination ACL on Windows.
    # Publish
    # all three files together. Concurrent runs can never merge their
    # artifacts.
    stage = out.parent / f".research-crypt-{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        Image.fromarray(mask).save(stage / "experimental_mask.png")
        Image.fromarray(overlay).save(stage / "overlay.png", compress_level=2)
        (stage / "experimental_result.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        current_directory = empty_directory_identity(out)
        if current_directory != initial_directory:
            raise ValueError(
                "The experimental output directory changed during analysis."
            )
        if current_directory is not None:
            out.rmdir()  # Can remove only the same, still-empty directory.
        stage.rename(out)
    finally:
        if stage.exists() and stage.resolve().parent == out.parent.resolve():
            shutil.rmtree(stage)


def main():
    """Run DSS crypt refinement on one calibrated source image."""
    parser = argparse.ArgumentParser(
        description="Run DSS crypt refinement on one calibrated colon H&E."
    )
    parser.add_argument(
        "image",
        type=Path,
        help=(
            "One native-resolution RGB photograph or single-ring slide export."
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="New or empty folder, separate from default analysis outputs.",
    )
    parser.add_argument(
        "--mpp",
        type=float,
        help=(
            "Verified native micrometres per pixel. Required without "
            "OME/scanner calibration."
        ),
    )
    parser.add_argument(
        "--model",
        choices=("dss-refined",),
        default="dss-refined",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--source-url",
        help="Optional original public image URL for provenance.",
    )
    parser.add_argument(
        "--display-name",
        help="Original filename when processing a temporary uploaded file.",
    )
    parser.add_argument(
        "--specimen-id", help="Optional specimen identifier for provenance."
    )
    parser.add_argument(
        "--observation-id",
        help="Optional image observation identifier for provenance.",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    try:
        initial_directory = empty_directory_identity(args.out)
        provenance = {
            k: v
            for k, v in {
                "url": args.source_url,
                "specimen_id": args.specimen_id,
                "observation_id": args.observation_id,
            }.items()
            if v
        }
        if args.display_name:
            provenance["image_name"] = args.display_name.replace(
                chr(92), "/"
            ).rsplit("/", 1)[-1]
        result = estimate(args.image, args.mpp, provenance, args.model)
        write_outputs(args.out, *result, initial_directory=initial_directory)
    except CalibrationRequired as exc:
        parser.exit(3, f"CALIBRATION_REQUIRED: {exc}\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"INPUT_OR_OUTPUT_ERROR: {exc}\n")
    print(
        (
            f"DSS crypt refinement ({result[3]['measurement']['status']}): "
            f"{args.out}"
        )
    )


if __name__ == "__main__":
    main()
