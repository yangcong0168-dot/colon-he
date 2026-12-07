"""Predict gland regions from H&E using the definition in Shan's manual
annotations.
"""

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .mucosa_context import build_network


TARGET_MPP = 1.0
THRESHOLD = 127
VERSION = "manual_mucosa_crypt_v1"
DEFAULT = (
    Path(__file__).resolve().parents[1] / "weights" / "crypt_challenger.json"
)


def load_crypt_challenger_model(path=None):
    """Load only the numeric NPZ weights of this project's from-scratch
    crypt model.
    """
    path = Path(path) if path is not None else DEFAULT
    spec = json.loads(path.read_text(encoding="utf-8"))
    if (spec["version"], spec["grid_mpp"], spec["score_threshold"]) != (
        VERSION,
        TARGET_MPP,
        THRESHOLD,
    ):
        raise ValueError("Unrecognized crypt segmentation model manifest.")
    weight_file = path.parent / spec["weights"]
    if hashlib.sha256(weight_file.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("Crypt model checksum differs from its manifest.")
    net = build_network("independent_crypt_unet")
    with np.load(weight_file, allow_pickle=False) as f:
        net.set_weights([f[f"arr_{i}"] for i in range(len(f.files))])
    return net


def working_rgb(rgb, mpp):
    """Return 1 µm RGB pixels without changing native field coverage."""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
    ):
        raise ValueError("Expected native H&E RGB data in uint8 format.")
    if not math.isfinite(mpp) or mpp <= 0:
        raise ValueError(
            "Provide a positive native calibration in micrometres per pixel."
        )
    h, w = rgb.shape[:2]
    dims = (
        max(1, round(w * mpp / TARGET_MPP)),
        max(1, round(h * mpp / TARGET_MPP)),
    )
    if min(dims) < 4:
        raise ValueError(
            "The field is too small for calibrated crypt segmentation."
        )
    if dims == (w, h):
        return rgb
    interpolation = cv2.INTER_AREA if mpp < TARGET_MPP else cv2.INTER_LINEAR
    return cv2.resize(rgb, dims, interpolation=interpolation)


def whitepoint(rgb):
    """Estimate the clipped 99th-percentile white level in each RGB channel."""
    sample = rgb[
        :: max(1, math.ceil(rgb.shape[0] / 450)),
        :: max(1, math.ceil(rgb.shape[1] / 450)),
    ]
    return np.clip(np.percentile(sample, 99, axis=(0, 1)), 232, 255).astype(
        np.float32
    )


def crypt_features(rgb, white, rng=None):
    """Extract three optical-density channels and calibrated stain/texture
    summaries.
    """
    od = -np.log(np.clip((rgb.astype(np.float32) + 1) / (white + 1), 0.008, 1))
    if rng is not None:
        od *= rng.uniform(0.84, 1.16, size=3) * rng.uniform(0.84, 1.16)
        od = np.maximum(0, od + rng.uniform(-0.015, 0.015, size=3)).astype(
            np.float32
        )
    r, g, b = cv2.split(od)
    hema = np.maximum(0, 1.88 * r - 1.02 * g - 0.56 * b)
    eosin = np.maximum(0, -1.27 * r + 2.12 * g - 0.47 * b)
    density = (r + g + b) / 3
    local = cv2.GaussianBlur(density, (0, 0), 3)
    variance = cv2.GaussianBlur(density * density, (0, 0), 3) - local * local
    return np.dstack(
        (
            r,
            g,
            b,
            hema,
            eosin,
            np.sqrt(np.maximum(variance, 0)),
            cv2.GaussianBlur(hema, (0, 0), 8),
            cv2.GaussianBlur(eosin, (0, 0), 8),
        )
    )


def crypt_challenger_scores(rgb, model=None, mpp=0.5):
    """Return native-aligned crypt scores. Measure scores > 127 within the
    mucosa.
    """
    if model is None or isinstance(model, (str, Path)):
        model = load_crypt_challenger_model(model)
    image = working_rgb(rgb, mpp)
    h, w = image.shape[:2]
    white = whitepoint(image)
    core, halo = 224, 48
    padx, pady = (-w) % core, (-h) % core
    padded = cv2.copyMakeBorder(
        image, halo, halo + pady, halo, halo + padx, cv2.BORDER_REFLECT_101
    )
    probability = np.empty((h + pady, w + padx), np.float32)
    tiles = [
        (y, x)
        for y in range(0, h + pady, core)
        for x in range(0, w + padx, core)
    ]
    for start in range(0, len(tiles), 2):
        coords = tiles[start : start + 2]
        batch = np.stack(
            [
                crypt_features(
                    padded[y : y + core + 2 * halo, x : x + core + 2 * halo],
                    white,
                )
                for y, x in coords
            ]
        )
        out = model(batch, training=False).numpy()
        for n, (y, x) in enumerate(coords):
            probability[y : y + core, x : x + core] = out[
                n, halo : halo + core, halo : halo + core, 0
            ]
    ih, iw = rgb.shape[:2]
    native = cv2.resize(
        probability[:h, :w], (iw, ih), interpolation=cv2.INTER_LINEAR
    )
    return (np.clip(native, 0, 1) * 255).astype(np.uint8)
