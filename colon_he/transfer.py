"""Frozen ImageNet features from up to 24 tissue-bearing H&E fields per
ring.

MobileNetV3Small architecture/weights:
https://keras.io/api/applications/mobilenet/ The input includes Keras'
published [0,255] preprocessing layer.
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np

WEIGHT_FILE = (
    Path(__file__).resolve().parents[1]
    / "weights"
    / "mobilenet_v3_small_imagenet.h5"
)
KERAS_MD5 = "d3e8ec802a04aa4fc771ee12a9a9b836"
FEATURE_VERSION = "mobilenet-v3-small-24-fields-v1"


def load_encoder(path=WEIGHT_FILE):
    """Construct the exact feature encoder published by Keras."""
    from tensorflow import keras

    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != KERAS_MD5:
            raise ValueError("Incorrect Keras MobileNetV3 no-top weights.")
    return keras.applications.MobileNetV3Small(
        input_shape=(224, 224, 3),
        include_top=False,
        weights=str(path),
        pooling="avg",
        include_preprocessing=True,
    )


def embedding(rgb, encoder, mpp_x=0.5, mpp_y=0.5):
    """Choose ordered tissue tiles around the section without seeing
    predictions.
    """
    height, width = rgb.shape[:2]
    img = cv2.resize(
        rgb,
        (round(width * mpp_x), round(height * mpp_y)),
        interpolation=cv2.INTER_AREA,
    )
    h, w = img.shape[:2]
    keep = (img.mean(2) < 227) & (np.ptp(img, axis=2) > 12)
    if not np.any(keep):
        raise ValueError("No stained tissue for transfer features.")
    yy, xx = np.nonzero(keep)
    cy, cx = yy.mean(), xx.mean()
    coords = []
    for y in range(0, h - 223, 112):
        for x in range(0, w - 223, 112):
            coverage = keep[y : y + 224, x : x + 224].mean()
            if coverage >= 0.35:
                coords.append((np.arctan2(y + 112 - cy, x + 112 - cx), y, x))
    if not coords:
        raise ValueError("Too little tissue to measure a 224 µm field.")
    coords.sort()
    indexes = (
        np.linspace(0, len(coords) - 1, min(len(coords), 24))
        .round()
        .astype(int)
    )
    patches = np.stack(
        [
            img[y : y + 224, x : x + 224]
            for _, y, x in (coords[i] for i in indexes)
        ]
    )
    embs = []
    for start in range(0, len(patches), 8):
        embs.append(
            encoder(
                patches[start : start + 8].astype(np.float32), training=False
            ).numpy()
        )
    return np.concatenate(embs).mean(0).astype(float), len(patches)
