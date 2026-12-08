"""Publish quality-checked murine H&E measurements while retaining raw
scores for audit.
"""

import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import camera, image_input

VERSION = "ring_quality_release_v1"
PREVIEW = 384
MIN_RING_UM = 800.0
CRITERIA = {
    "preview_long_side": PREVIEW,
    "min_color_deficit": 14.0,
    "min_local_residual": 4.0,
    "gaussian_sigma": 2.0,
    "min_texture_fraction": 0.01,
    "min_cell_fraction": 0.01,
    "min_texture_cells": 3,
    "grid_cells_per_axis": 4,
    "min_whole_ring_short_side_um": MIN_RING_UM,
}
QUALITY_SIGNATURE = hashlib.sha256(
    json.dumps([VERSION, CRITERIA], sort_keys=True).encode()
).hexdigest()


def _size(width, height):
    """Scale preview dimensions proportionally without enlarging the image."""
    ratio = min(1.0, PREVIEW / max(width, height))
    return max(1, round(width * ratio)), max(1, round(height * ratio))


def _slide_preview(path, mpp, fallback):
    """Read a calibrated, memory-bounded thumbnail from a whole-slide image."""
    import openslide

    with openslide.OpenSlide(str(path)) as slide:
        w, h = slide.dimensions
        props = slide.properties
        keys = (openslide.PROPERTY_NAME_MPP_X, openslide.PROPERTY_NAME_MPP_Y)
        detected = None
        if all(key in props for key in keys):
            vals = tuple(float(props[key]) for key in keys)
            if image_input._valid_pair(vals):
                detected = (*vals, "OpenSlide")
        mx, my, _ = image_input._scale(detected, mpp, fallback)
        image_input._target(w, h, mx, my)
        ow, oh = _size(w, h)
        level = slide.get_best_level_for_downsample(max(w / ow, h / oh))
        lw, lh = slide.level_dimensions[level]
        if lw * lh <= 4_000_000:
            return np.asarray(slide.get_thumbnail((ow, oh)).convert("RGB"))
        # Some WSIs expose a single native level. Sample one row per preview
        # row so a full native-resolution slide is never materialized.
        result = np.empty((oh, ow, 3), np.uint8)
        ds = slide.level_downsamples[level]
        for iy in range(oh):
            y = min(lh - 1, int((iy + 0.5) * lh / oh))
            rgba = slide.read_region((0, round(y * ds)), level, (lw, 1))
            row = Image.new("RGB", rgba.size, "white")
            row.paste(rgba, mask=rgba.getchannel("A"))
            result[iy] = np.asarray(row.resize((ow, 1), Image.Resampling.BOX))[
                0
            ]
        return result


def _preview(path, mpp, fallback):
    """Read an oriented RGB preview after checking format and physical
    scale.
    """
    suffix = path.suffix.lower()
    if suffix not in image_input.FORMATS:
        raise ValueError(
            "Use a color H&E image in PNG, JPEG, TIFF, SVS or NDPI format."
        )
    if suffix in {".svs", ".ndpi"}:
        return _slide_preview(path, mpp, fallback)
    with Image.open(path) as im:
        if getattr(im, "n_frames", 1) > 1:
            if suffix in {".tif", ".tiff"}:
                import tifffile

                with tifffile.TiffFile(path) as tf:
                    pyramid = (
                        len(tf.series) == 1 and len(tf.series[0].levels) > 1
                    )
                if pyramid:
                    return _slide_preview(path, mpp, fallback)
            raise ValueError(
                "This file contains multiple frames. Export one color section."
            )
        if im.mode not in {"RGB", "RGBA"}:
            raise ValueError("A color brightfield H&E image is required.")
        if im.width * im.height > image_input.MAX_RASTER_PIXELS:
            raise ValueError(
                "The raster image is too large. Export a single calibrated "
                "colon ring or use a pyramidal slide."
            )
        mx, my, _ = image_input._scale(
            image_input._raster_calibration(im), mpp, fallback
        )
        image_input._target(im.width, im.height, mx, my)
        orientation = im.getexif().get(274, 1)
        # JPEG draft decodes at a low resolution; preserve the single-image
        # scale and format limits used by the frozen image reader.
        if im.format == "JPEG":
            im.draft("RGB", _size(im.width, im.height))
        im.thumbnail((PREVIEW, PREVIEW), Image.Resampling.LANCZOS)
        small = ImageOps.exif_transpose(im) if orientation != 1 else im
        if small.mode == "RGBA":
            composite = Image.new("RGB", small.size, "white")
            composite.paste(small, mask=small.getchannel("A"))
            small = composite
        return np.asarray(small.convert("RGB"))


def tissue_evidence(rgb):
    """Measure spatially distributed stained texture independently of
    model predictions.
    """
    h, w = rgb.shape[:2]
    glass = camera.bright_glass(rgb)
    values = rgb.astype(np.float32)
    smooth = cv2.GaussianBlur(values, (0, 0), CRITERIA["gaussian_sigma"])
    darker = np.max(glass - values, axis=2) >= CRITERIA["min_color_deficit"]
    textured = (
        np.max(np.abs(values - smooth), axis=2)
        >= CRITERIA["min_local_residual"]
    )
    region = np.ones((h, w), dtype=bool)
    ry, rx = max(1, round(h * 0.01)), max(1, round(w * 0.01))
    region[:ry] = region[-ry:] = False
    region[:, :rx] = region[:, -rx:] = False
    region[round(0.87 * h) :, round(0.79 * w) :] = False
    positive = region & darker & textured
    fraction = int(positive.sum()) / max(1, int(region.sum()))
    cells = 0
    for yy in np.array_split(np.arange(h), 4):
        for xx in np.array_split(np.arange(w), 4):
            ix = np.ix_(yy, xx)
            eligible = int(region[ix].sum())
            if (
                eligible
                and positive[ix].sum() / eligible
                >= CRITERIA["min_cell_fraction"]
            ):
                cells += 1
    return {
        "texture_fraction": fraction,
        "positive_grid_cells": cells,
        "bright_glass_rgb": glass.tolist(),
        "preview_size_px": [w, h],
        "sufficient": bool(
            fraction >= CRITERIA["min_texture_fraction"]
            and cells >= CRITERIA["min_texture_cells"]
        ),
    }


def grade_disposition(size, mx, my, decision):
    """Return geometry/color grade eligibility, independent of trained
    predictions.
    """
    width, height = size
    short_um = min(width * mx, height * my)
    partial = short_um < MIN_RING_UM
    if partial:
        shan, impc = "withheld_partial_field", "withheld_partial_field"
    elif decision == "review":
        shan, impc = "withheld_color_review", "withheld_color_review"
    else:
        shan = "withheld_camera_color" if decision == "corrected" else None
        impc = None
    return {
        "short_side_um": short_um,
        "partial_field": partial,
        "camera_decision": decision,
        "shan_withheld_reason": shan,
        "impc_withheld_reason": impc,
    }


def _public_scores(result, quality):
    """Apply field and color checks to scores while retaining raw
    predictions.
    """
    dispositions = grade_disposition(
        result["source_size_px"],
        result["source_mpp_x"],
        result["source_mpp_y"],
        result["camera_color"].get(
            "grade_decision", result["camera_color"]["decision"]
        ),
    )
    quality.update(
        **dispositions,
        acquisition_measurement_status=result["measurement_status"],
    )
    partial = dispositions["partial_field"]
    if partial:
        result["measurement_status"] = "review_partial_field"
        result["qc_flags"].append("partial_field_below_800um")
    if reason := dispositions["shan_withheld_reason"]:
        result["raw_shan_injury"] = result["injury"]
        result["injury"] = {"status": reason, "score_z": None, "band": None}
    if (
        dispositions["impc_withheld_reason"]
        and "impc_epithelial_injury" in result
    ):
        result["raw_impc_epithelial_injury"] = result["impc_epithelial_injury"]
        result["impc_epithelial_injury"] = {
            "status": dispositions["impc_withheld_reason"],
            "score": None,
            "grade": None,
        }
    quality["public_shan_status"] = result["injury"].get("status")
    quality["public_impc_status"] = result.get(
        "impc_epithelial_injury", {}
    ).get("status")


class InsufficientImage(ValueError):
    """No spatially supported stained texture in the source preview."""


def preflight(path, mpp=None, fallback_mpp=None):
    """Check source format, physical scale and distributed tissue before
    model inference.
    """
    try:
        preview = _preview(Path(path), mpp, fallback_mpp)
    except ValueError as err:
        message = str(err)
        if "field is smaller" in message.lower():
            raise ValueError(
                f"The field is too small for the model. {message}"
            ) from err
        if "field exceeds" in message.lower():
            raise ValueError(
                "The field is too large. "
                f"Select a single colon ring. {message}"
            ) from err
        if any(
            word in message.lower()
            for word in ("scale", "pixel size", "calibration", "pixel scale")
        ):
            raise ValueError(
                "Check the source pixel size (µm/px) and "
                f"the embedded calibration. {message}"
            ) from err
        raise
    evidence = tissue_evidence(preview)
    if not evidence["sufficient"]:
        raise InsufficientImage(
            "Too little stained tissue texture is visible for reliable "
            "analysis. Upload a clear H&E image of a colon section."
        )
    return evidence


def analyze(
    path,
    destination,
    *,
    mpp=None,
    fallback_mpp=None,
    weights=None,
    display_name=None,
):
    """Release measurements only after score-independent image and
    acquisition checks.
    """
    path, destination = Path(path), Path(destination)
    if destination.exists():
        raise ValueError(
            "The output directory already exists. Choose a new results "
            "directory."
        )
    initial_stat = path.stat()
    evidence = preflight(path, mpp, fallback_mpp)
    current_stat = path.stat()
    if (
        initial_stat.st_dev,
        initial_stat.st_ino,
        initial_stat.st_size,
        initial_stat.st_mtime_ns,
    ) != (
        current_stat.st_dev,
        current_stat.st_ino,
        current_stat.st_size,
        current_stat.st_mtime_ns,
    ):
        raise ValueError(
            "The image changed during quality checks. Select a stable "
            "source file."
        )
    with path.open("rb") as source:
        source_hash = hashlib.file_digest(source, "sha256").hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "result"
        result = camera.analyze(
            path,
            stage,
            mpp=mpp,
            fallback_mpp=fallback_mpp,
            weights=weights,
            display_name=display_name,
        )
        if result["input_sha256"] != source_hash:
            raise ValueError(
                "The image changed during analysis. Restart with a stable "
                "source file."
            )
        quality = {
            "version": VERSION,
            "precheck": evidence,
            "acquisition_model_signature": result["model_signature"],
        }
        _public_scores(result, quality)
        result["image_quality"] = quality
        result["model_signature"] = hashlib.sha256(
            f"{result['model_signature']}|{QUALITY_SIGNATURE}".encode()
        ).hexdigest()
        (stage / "summary.json").write_text(
            json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
        )
        if destination.exists():
            raise ValueError(
                "The output directory was created during analysis. Choose a "
                "new results directory."
            )
        stage.rename(destination)
    return result
