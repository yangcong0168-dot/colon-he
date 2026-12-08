"""Acquisition-aware crypt measurement around the frozen raw-image analysis."""

import hashlib
import json
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import pipeline
from .glands import ROOT
from .image_input import load_section

VERSION = "bright_glass_v1"
RAW_FIELDS = (
    "measurement_status",
    "mucosa_area_mm2",
    "crypt_area_mm2",
    "crypt_area_pct",
    "crypt_component_count",
)
CRITERIA = {
    "required_corrected_dice": 0.80,
    "required_dice_gain": 0.15,
    "min_channel_span": 36,
    "min_peak_level": 210,
    "min_floor_level": 90,
    "glass_channel_tolerance": 15,
    "min_glass_fraction": 0.04,
}


def _glass_grid(rgb):
    """Sample interior RGB pixels for estimating the glass background."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
    ):
        raise ValueError("Expected an RGB uint8 image.")
    h, w = rgb.shape[:2]
    if min(h, w) < 2:
        raise ValueError(
            "A glass estimate requires at least two pixels in both dimensions."
        )
    margin_y, margin_x = round(h * 0.05), round(w * 0.05)
    step = max(1, math.ceil(max(h, w) / 900))
    grid = rgb[margin_y : h - margin_y : step, margin_x : w - margin_x : step]
    return grid.reshape(-1, 3).astype(np.float32)


def _estimate(pixels):
    """Take the channel medians of the brightest two percent of sampled
    pixels.
    """
    luminance = pixels @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    count = max(1, math.ceil(len(pixels) * 0.02))
    bright = np.argpartition(luminance, -count)[-count:]
    return np.median(pixels[bright], axis=0)


def bright_glass(rgb):
    """Return the central bright-glass RGB estimate on the native 8-bit
    scale.
    """
    return _estimate(_glass_grid(rgb))


def scale_color(rgb, gains):
    """Apply per-channel rounded, clipped gains without allocating a float
    image.
    """
    table = np.arange(256, dtype=np.float32)[:, None] * np.asarray(gains)
    return cv2.LUT(
        rgb, np.clip(np.rint(table), 0, 255).astype(np.uint8)[None, :, :]
    )


def correction_qualified(tinted, white_balanced):
    """Check the corrected Dice score and its gain against the release
    limits.
    """
    if not all(
        math.isfinite(value) and 0 <= value <= 1
        for value in (tinted, white_balanced)
    ):
        raise ValueError(
            "Camera qualification requires two valid development Dice values."
        )
    return (
        white_balanced >= CRITERIA["required_corrected_dice"]
        and white_balanced + 1e-12 >= tinted + CRITERIA["required_dice_gain"]
    )


def load_camera_policy(weights=None):
    """Load the qualified release and verify that the local segmentation
    settings match.
    """
    weights = Path(weights or ROOT / "weights")
    spec = json.loads(
        (weights / "camera_policy.json").read_text(encoding="utf-8")
    )
    if spec["version"] != VERSION or spec["criteria"] != CRITERIA:
        raise ValueError("Unknown camera acquisition policy.")
    expected = spec["reference_segmentation_settings_sha256"]
    verified = all(
        hashlib.sha256((weights / name).read_bytes()).hexdigest()
        == expected[name]
        for name in ("mucosa_model.json", "gland_settings.json")
    )
    values = spec["development_crypt_dice_mouse_macro"]
    qualified = correction_qualified(
        values["tinted"], values["white_balanced"]
    )
    if qualified != spec["correction_qualified"]:
        raise ValueError(
            "Camera policy qualification disagrees with the development "
            "measurements."
        )
    signature = hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "version": VERSION,
        "qualified": qualified,
        "settings_verified": verified,
        "signature": signature,
    }


def _assess_color(rgb, policy):
    """Assess the native glass background and legacy grade eligibility."""
    samples = _glass_grid(rgb)
    glass = _estimate(samples)
    fraction = float(
        np.mean(
            np.all(
                np.abs(samples - glass) <= CRITERIA["glass_channel_tolerance"],
                axis=1,
            )
        )
    )
    cast = bool(
        glass.max() - glass.min() >= CRITERIA["min_channel_span"]
        and glass.max() >= CRITERIA["min_peak_level"]
        and glass.min() >= CRITERIA["min_floor_level"]
    )
    stable = fraction >= CRITERIA["min_glass_fraction"]
    correct = bool(
        cast and stable and policy["qualified"] and policy["settings_verified"]
    )
    decision = "corrected" if correct else "review" if cast else "unchanged"
    gains = 255 / glass if correct else np.ones(3, np.float32)
    info = {
        "version": VERSION,
        "decision": decision,
        "strong_cast": cast,
        "stable_glass": stable,
        "glass_fraction": fraction,
        "bright_glass_rgb": glass.tolist(),
        "gains_rgb": gains.tolist(),
        "corrected": correct,
        "development_gate_passed": policy["qualified"],
        "segmentation_settings_verified": policy["settings_verified"],
    }
    return info


def prepare_segmentation_rgb(rgb, policy):
    """Apply the original camera transform for legacy study reproduction."""
    info = _assess_color(rgb, policy)
    if info["corrected"]:
        return scale_color(
            rgb, np.asarray(info["gains_rgb"], np.float32)
        ), info
    return rgb, info


def _review_native_crypts(info, result):
    """Apply the native-color residual model's acquisition review rules."""
    info["grade_decision"] = info["decision"]
    info["segmentation_input"] = "native_rgb"
    info["corrected"] = False
    info["gains_rgb"] = [1.0, 1.0, 1.0]
    glass_ok = (
        info["glass_fraction"] >= 0.05 and min(info["bright_glass_rgb"]) >= 100
    )
    color_review = info["strong_cast"] or not glass_ok
    info["decision"] = "review" if color_review else "unchanged"
    if color_review:
        result["measurement_status"] = "review_color_cast"
        result["qc_flags"].append(
            "strong_color_cast_review"
            if info["strong_cast"]
            else "review_crypt_whitepoint"
        )
    if result["scale_source"] not in {"provided", "OME", "OpenSlide"}:
        result["qc_flags"].append("review_crypt_calibration")
        if result["measurement_status"] == "available":
            result["measurement_status"] = "review_crypt_calibration"
        if result["crypt_area_pct"] is not None:
            result["unreviewed_crypt_area_pct"] = result["crypt_area_pct"]
            result["crypt_area_pct"] = None


def analyze(
    path,
    destination,
    *,
    mpp=None,
    fallback_mpp=None,
    weights=None,
    display_name=None,
):
    """Analyze native H&E once and audit the camera and physical scale."""
    path, destination = Path(path), Path(destination)
    if destination.exists():
        raise ValueError("Choose a new result directory.")
    weights = Path(weights or ROOT / "weights").resolve()
    policy = load_camera_policy(weights)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        stage = Path(directory) / "result"
        result = pipeline.analyze(
            path,
            stage,
            mpp=mpp,
            fallback_mpp=fallback_mpp,
            weights=weights,
            display_name=display_name,
        )
        section = load_section(path, mpp, fallback_mpp=fallback_mpp)
        with path.open("rb") as source:
            if (
                hashlib.file_digest(source, "sha256").hexdigest()
                != result["input_sha256"]
            ):
                raise ValueError(
                    "The source image changed during acquisition analysis."
                )
        info = _assess_color(section.rgb, policy)
        signature = result["model_signature"]
        info["baseline_model_signature"] = signature
        info["baseline_qc_flags"] = list(result["qc_flags"])
        info["raw_measurements"] = {k: result[k] for k in RAW_FIELDS}
        info["injury_model_inputs"] = (
            "original image with each grade model's own preprocessing"
        )
        result["raw_crypt_area_pct"] = result["crypt_area_pct"]
        result["model_signature"] = hashlib.sha256(
            f"{signature}|{policy['signature']}".encode()
        ).hexdigest()
        result["camera_color"] = info
        _review_native_crypts(info, result)
        if info["strong_cast"]:
            result["qc_flags"].append("raw_shan_grade_color_sensitive")
        (stage / "summary.json").write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
        )
        if destination.exists():
            raise ValueError("Choose a new result directory.")
        stage.rename(destination)
    return result
