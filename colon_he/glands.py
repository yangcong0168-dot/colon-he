"""Crypt probabilities with Shan et al.'s released gland U-Net.

Reference: https://doi.org/10.1371/journal.pone.0252429
Weights and inference notebook: https://osf.io/s93hw/
The 512-pixel tiles, BGR input, per-tile normalization and overlap voting
follow 2.predict.ipynb. The accumulators are explicitly initialized to zero.
"""

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

WEIGHT_SHA256 = (
    "a5d2bec8c874501e136cd6ca0c2773be5680781fba50a837e8b1c420360243a3"
)
PATCH = 512
STRIDE = 300
TARGET_MPP = 0.5
ROOT = Path(__file__).resolve().parents[1]


def load_gland_model(path=None):
    """Read the checksum-verified published network, without optimizer
    state.
    """
    filename = Path(path) if path else ROOT / "weights" / "gland_unet.hdf5"
    if not filename.is_file():
        raise FileNotFoundError(
            f"Missing Shan model at {filename}; "
            "run python tools/fetch_weights.py."
        )
    with filename.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != WEIGHT_SHA256:
            raise ValueError("Unexpected SHA-256 for gland_unet.hdf5.")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "6")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
    import tensorflow as tf

    model = tf.keras.models.load_model(filename, compile=False)
    if tuple(model.input_shape[1:]) != (PATCH, PATCH, 3) or tuple(
        model.output_shape[1:]
    ) != (PATCH, PATCH, 1):
        raise ValueError("Unexpected gland U-Net architecture.")
    return model


def _starts(length):
    """Choose overlapping tile origins that include the last image edge."""
    last = length - PATCH
    return list(range(0, last, STRIDE)) + [last]


def gland_scores(rgb, model):
    """Return uint8 scores aligned to an RGB image at 0.5 micrometres per
    pixel.
    """
    height, width = rgb.shape[:2]
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an 8-bit RGB image.")
    if min(height, width) < PATCH:
        raise ValueError(
            "Provide a colon section at least 256 µm wide and high."
        )
    scores = np.zeros((height, width), dtype=np.float64)
    votes = np.zeros((height, width), dtype=np.uint8)
    for x in _starts(width):
        for y in _starts(height):
            tile = cv2.cvtColor(
                rgb[y : y + PATCH, x : x + PATCH], cv2.COLOR_RGB2BGR
            )
            tile = cv2.normalize(
                tile, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8UC3
            )
            batch = tile[None].astype(np.float32) / 255.0
            prob = model([batch], training=False).numpy()[0, :, :, 0]
            x0, y0 = 48 if x else 0, 48 if y else 0
            x1 = 465 if x + PATCH < width else PATCH
            y1 = 465 if y + PATCH < height else PATCH
            area = np.s_[y + y0 : y + y1, x + x0 : x + x1]
            scores[area] += prob[y0:y1, x0:x1]
            votes[area] += 1
    if not votes.all() or not np.isfinite(scores).all():
        raise RuntimeError("Incomplete or non-finite gland probability map.")
    scores /= votes
    return (np.clip(scores, 0, 1, out=scores) * 255).astype(np.uint8)
