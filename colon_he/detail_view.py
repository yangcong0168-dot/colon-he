"""Prepare aligned source and mask layers for a completed analysis."""

import hashlib
import math
import shutil
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .image_input import load_section

LAYER_FILES = {"source.jpg": "image/jpeg", "labels.png": "image/png"}
MAX_SIDE = 2400


def _display_mask(path, grid, size):
    """Validate an analysis mask and resample it without mixing labels."""
    with Image.open(path) as im:
        if im.size != grid or im.mode != "L":
            raise ValueError(
                "The mask and source image use different analysis grids."
            )
        return np.array(
            im.resize(size, Image.Resampling.NEAREST), dtype=np.uint8
        )


def write_detail_layers(
    path, destination, summary, *, mpp=None, fallback_mpp=None
):
    """Publish an RGB JPEG and a label PNG with a transparent background."""
    destination = Path(destination)
    with Path(path).open("rb") as image_file:
        if (
            hashlib.file_digest(image_file, "sha256").hexdigest()
            != summary["input_sha256"]
        ):
            raise ValueError(
                "The source image for close inspection differs "
                "from the image used for analysis."
            )
    section = load_section(path, mpp, fallback_mpp=fallback_mpp)
    height, width = section.rgb.shape[:2]
    grid = (width, height)
    if tuple(summary["mask_size_px"]) != grid or not all(
        (
            math.isclose(section.mpp_x, summary["mask_mpp_x"], rel_tol=1e-8),
            math.isclose(section.mpp_y, summary["mask_mpp_y"], rel_tol=1e-8),
        )
    ):
        raise ValueError(
            "The image and mask differ in pixel alignment "
            "or spatial calibration."
        )
    factor = min(1.0, MAX_SIDE / max(grid))
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    rgb = Image.fromarray(section.rgb).resize(size, Image.Resampling.LANCZOS)
    del section
    crypt = _display_mask(destination / "crypt_mask.png", grid, size)
    mucosa = _display_mask(destination / "mucosa_mask.png", grid, size)
    labels = (crypt > 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        mucosa, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(labels, contours, -1, 2, max(1, round(max(size) / 800)))
    # Gold crypts and teal mucosal edges match the overview palette.
    layer = Image.fromarray(labels).convert("P")
    layer.putpalette([0, 0, 0, 247, 177, 37, 0, 108, 125] + [0] * 759)
    stage = destination / (".detail-" + uuid.uuid4().hex)
    stage.mkdir()
    try:
        rgb.save(
            stage / "source.jpg", quality=90, subsampling=0, optimize=True
        )
        layer.save(stage / "labels.png", transparency=0, optimize=True)
        stage.rename(destination / "detail")
    finally:
        if stage.exists():
            shutil.rmtree(stage)
