"""Public H&E results with structural plausibility checks and inherited
file access.
"""

import hashlib
import json
import math
import shutil
import tempfile
import uuid
from pathlib import Path

from . import analysis

VERSION = "structural_extent_release_v1"
CRITERIA = {
    "min_mucosa_frame_fraction": 0.95,
    "min_stable_glass_fraction": 0.05,
    "min_sum_exclusive": 1.05,
}
SIGNATURE = hashlib.sha256(
    json.dumps([VERSION, CRITERIA], sort_keys=True).encode()
).hexdigest()
DETECTION_VERSION = "zero_crypt_detection_review_v1"

# These endpoint descriptions are embedded in earlier fitted models and saved
# results.
_LEGACY_ENDPOINTS = {
    "同鼠同张切片的上皮评分": (
        "the epithelial score for this section of the same mouse"
    ),
    "同鼠两个结肠部位上皮评分的平均值": (
        "the mean epithelial score across two colon sites in the same mouse"
    ),
}


def translate_endpoint_labels(result):
    """Translate legacy descriptive labels without changing scores or
    unfamiliar endpoints.
    """
    for key in ("impc_epithelial_injury", "raw_impc_epithelial_injury"):
        score = result.get(key)
        if score and score.get("endpoint") in _LEGACY_ENDPOINTS:
            score["endpoint"] = _LEGACY_ENDPOINTS[score["endpoint"]]


def _check_extent(result):
    """Flag implausible mucosal extent using frame area and visible glass."""
    w, h = result["mask_size_px"]
    frame_mm2 = w * h * result["mask_mpp_x"] * result["mask_mpp_y"] / 1e6
    if not math.isfinite(frame_mm2) or frame_mm2 <= 0:
        raise ValueError(
            "The calibrated field area for the measurement masks is invalid."
        )
    mucosa = result["mucosa_area_mm2"] / frame_mm2
    glass = result["camera_color"]["glass_fraction"]
    if not (0 <= mucosa <= 1 + 1e-12 and 0 <= glass <= 1):
        raise ValueError(
            "The pixel area fraction for mucosa or glass is invalid."
        )
    flag = (
        not result["image_quality"]["partial_field"]
        and result["camera_color"]["stable_glass"]
        and mucosa >= CRITERIA["min_mucosa_frame_fraction"]
        and glass >= CRITERIA["min_stable_glass_fraction"]
        and mucosa + glass > CRITERIA["min_sum_exclusive"] + 1e-12
    )
    previous = result["model_signature"]
    result["structural_qc"] = {
        "version": VERSION,
        "input_model_signature": previous,
        "measurement_status_before_review": result["measurement_status"],
        "mask_grid_area_mm2": frame_mm2,
        "mucosa_frame_fraction": mucosa,
        "bright_glass_grid_fraction": glass,
        "review_triggered": bool(flag),
    }
    result["model_signature"] = hashlib.sha256(
        f"{previous}|{SIGNATURE}".encode()
    ).hexdigest()
    if flag:
        result.setdefault(
            "unreviewed_crypt_area_pct", result["crypt_area_pct"]
        )
        result["crypt_area_pct"] = None
        result["measurement_status"] = "review_mucosa_extent"
        result["qc_flags"].append("review_mucosa_extent")


def _copy_contents(source, stage):
    # Recreate directories and regular files. Copy content only so published
    # artifacts inherit the actual destination's file permissions.
    """Copy regular result files into staging with destination permissions."""
    for item in source.iterdir():
        destination = stage / item.name
        if item.is_symlink():
            raise ValueError(
                "The analysis output contains an unexpected file link."
            )
        if item.is_dir():
            destination.mkdir()
            _copy_contents(item, destination)
        elif item.is_file():
            with item.open("rb") as raw, destination.open("xb") as output:
                shutil.copyfileobj(raw, output, length=1024 * 1024)
        else:
            raise ValueError(
                "The analysis output contains an unsupported file type."
            )


def check_detection(result):
    """Record an empty crypt mask as a detection limit, retaining original
    computed areas.
    """
    if "crypt_detection_review" in result:
        raise ValueError("The zero-detection review was already applied.")
    has_mucosa = result["mucosa_area_mm2"] > 0
    no_crypts = has_mucosa and result["crypt_area_mm2"] == 0
    previous = result["model_signature"]
    result["crypt_detection_review"] = {
        "version": DETECTION_VERSION,
        "input_model_signature": previous,
        "no_crypts_in_predicted_mucosa": no_crypts,
        "measurement_status_before_review": result["measurement_status"],
    }
    status = result["measurement_status"]
    if no_crypts and status == "available":
        result["measurement_status"] = "review_no_detected_crypts"
        result["qc_flags"].append("review_no_detected_crypts")
    # The field-size check can supersede the color-review status on a small
    # crop.
    # Its earlier acquisition decision remains relevant to every area
    # percentage.
    acquisition_status = result.get("image_quality", {}).get(
        "acquisition_measurement_status"
    )
    unsupported_color = (
        status == "review_color_cast"
        or acquisition_status == "review_color_cast"
    )
    if status == "review_partial_field" and unsupported_color:
        result["crypt_detection_review"]["fraction_withheld_reason"] = (
            "unsupported_color_in_partial_field"
        )
    if (no_crypts or unsupported_color) and result[
        "crypt_area_pct"
    ] is not None:
        result.setdefault(
            "unreviewed_crypt_area_pct", result["crypt_area_pct"]
        )
        result["crypt_area_pct"] = None
    result["model_signature"] = hashlib.sha256(
        f"{previous}|{DETECTION_VERSION}".encode()
    ).hexdigest()


def analyze(
    path,
    destination,
    *,
    mpp=None,
    fallback_mpp=None,
    weights=None,
    display_name=None,
):
    """Publish one complete result using ordinary destination-inherited
    access controls.
    """
    destination = Path(destination).absolute()
    if destination.exists():
        raise ValueError(
            "The output directory already exists. Choose a new directory."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        private = Path(scratch) / "result"
        result = analysis.analyze(
            path,
            private,
            mpp=mpp,
            fallback_mpp=fallback_mpp,
            weights=weights,
            display_name=display_name,
        )
        _check_extent(result)
        check_detection(result)
        translate_endpoint_labels(result)
        stage = destination.parent / f".release-{uuid.uuid4().hex}"
        stage.mkdir()
        try:
            _copy_contents(private, stage)
            (stage / "summary.json").write_text(
                json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
            )
            if destination.exists():
                raise ValueError(
                    "The output directory was created during analysis. "
                    "Choose a new directory."
                )
            stage.rename(destination)
        finally:
            if (
                stage.exists()
                and stage.resolve().parent == destination.parent.resolve()
            ):
                shutil.rmtree(stage)
    return result
