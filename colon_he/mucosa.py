"""CPU segmentation of colonic mucosa in a calibrated mouse H&E
cross-section.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


GRID_MPP = 3.0
FEATURE_VERSION = "murine_he_multiscale_v1"
DEFAULT_MODEL = (
    Path(__file__).resolve().parents[1] / "weights" / "mucosa_model.json"
)


@dataclass
class MucosaModel:
    """Store the fitted mucosa classifier, decision threshold, and backend."""

    forest: object
    threshold: float
    backend: str = "rtrees"


def load_mucosa_model(path=None):
    """Load the model manifest and its adjacent OpenCV forest; no pickle
    is used.
    """
    manifest = Path(path) if path is not None else DEFAULT_MODEL
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        spec["feature_version"] != FEATURE_VERSION
        or spec["grid_mpp"] != GRID_MPP
    ):
        raise ValueError(
            "The mucosa weights and image feature definitions differ."
        )
    threshold = float(spec["vote_threshold"])
    if not 0 < threshold < 1:
        raise ValueError("Invalid mucosa vote threshold.")
    backend = spec.get("backend", "rtrees")
    if backend not in {"rtrees", "context_unet"}:
        raise ValueError(f"Unknown mucosa prediction backend {backend!r}.")
    key = "forest" if backend == "rtrees" else "network"
    weights = manifest.parent / spec[key]
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if (
        hashlib.sha256(weights.read_bytes()).hexdigest()
        != spec[f"{key}_sha256"]
    ):
        raise ValueError(
            "The mucosa weights do not match their model manifest."
        )
    if backend == "context_unet":
        from .mucosa_context import load_network

        return MucosaModel(load_network(weights), threshold, backend)
    forest = cv2.ml.RTrees_load(str(weights))
    if not forest.isTrained():
        raise ValueError("OpenCV could not load a trained mucosa classifier.")
    return MucosaModel(forest, threshold)


def _gaussian(values, sigma_um):
    """Smooth the feature map using a blur radius specified in micrometres."""
    return cv2.GaussianBlur(
        values, (0, 0), sigma_um / GRID_MPP, borderType=cv2.BORDER_REPLICATE
    )


def section_features(rgb, mpp):
    """Calculate physically scaled H&E color, nuclear texture and context
    on a 3 µm grid.
    """
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
    ):
        raise ValueError("Supply an RGB uint8 H&E image with three channels.")
    if not math.isfinite(mpp) or mpp <= 0:
        raise ValueError(
            "The original isotropic pixel size must be positive, in "
            "micrometres."
        )
    h, w = rgb.shape[:2]
    target = (
        max(1, round(w * mpp / GRID_MPP)),
        max(1, round(h * mpp / GRID_MPP)),
    )
    if min(target) < 4:
        raise ValueError("The field is too small to evaluate mucosal context.")

    # Keep a higher-resolution estimate of dark nuclear material before
    # reducing
    # to the working grid. This avoids averaging a dark nucleus into a pale
    # tile.
    micro_mpp = max(1.0, mpp)
    micro_size = (
        max(1, round(w * mpp / micro_mpp)),
        max(1, round(h * mpp / micro_mpp)),
    )
    micro = (
        cv2.resize(rgb, micro_size, interpolation=cv2.INTER_AREA)
        if micro_size != (w, h)
        else rgb
    )
    sample = micro[
        :: max(1, math.ceil(micro.shape[0] / 360)),
        :: max(1, math.ceil(micro.shape[1] / 360)),
    ]
    white = np.clip(np.percentile(sample, 99, axis=(0, 1)), 232, 255).astype(
        np.float32
    )
    nuclei = (
        (micro[:, :, 0] < 0.73 * white[0])
        & (micro[:, :, 1] < 0.69 * white[1])
        & (
            micro[:, :, 0].astype(np.int16)
            < micro[:, :, 2].astype(np.int16) + 4
        )
    )
    dark = cv2.resize(
        nuclei.astype(np.float32), target, interpolation=cv2.INTER_AREA
    )
    small = cv2.resize(micro, target, interpolation=cv2.INTER_AREA)
    od = -np.log(
        np.clip((small.astype(np.float32) + 1) / (white + 1), 0.008, 1)
    )
    red, green, blue = cv2.split(od)
    hema = np.maximum(0, 1.88 * red - 1.02 * green - 0.56 * blue)
    eosin = np.maximum(0, -1.27 * red + 2.12 * green - 0.47 * blue)
    density = (red + green + blue) / 3
    pale = (density < 0.08).astype(np.float32)
    pink = (eosin > hema + 0.10).astype(np.float32)
    # Geometric structure of local contrast distinguishes elongated, aligned
    # muscle bundles from densely packed glands and scattered dark cells.
    dx = cv2.Sobel(density, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    dy = cv2.Sobel(density, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    planes = [red, green, blue, hema, eosin, dark]
    for sigma in (7.5, 18.0, 42.0, 90.0):
        mean_h = _gaussian(hema, sigma)
        mean_e = _gaussian(eosin, sigma)
        mean_d = _gaussian(density, sigma)
        var_d = np.maximum(
            0, _gaussian(density * density, sigma) - mean_d * mean_d
        )
        planes.extend(
            (
                mean_h,
                mean_e,
                _gaussian(dark, sigma),
                _gaussian(pale, sigma),
                _gaussian(pink, sigma),
                np.sqrt(var_d),
            )
        )
        if sigma <= 42:
            xx = _gaussian(dx * dx, sigma)
            yy = _gaussian(dy * dy, sigma)
            xy = _gaussian(dx * dy, sigma)
            planes.extend(
                (xx + yy, np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-5))
            )
    return np.stack(planes, axis=-1).astype(np.float32, copy=False)


def vote_map(features, forest):
    """Return positive vote fractions on the working grid in bounded
    batches.
    """
    h, w, channels = features.shape
    if forest.getVarCount() != channels:
        raise ValueError(
            "The classifier expects a different number of features."
        )
    data = features.reshape(-1, channels)
    out = np.empty(len(data), np.float32)
    for start in range(0, len(data), 65536):
        votes = forest.getVotes(data[start : start + 65536], 0)
        positive = np.flatnonzero(votes[0] == 1)
        if len(positive) != 1:
            raise ValueError(
                "The trained forest has no positive mucosa class."
            )
        out[start : start + len(votes) - 1] = votes[1:, positive[0]] / votes[
            1:
        ].sum(axis=1)
    return _gaussian(out.reshape(h, w), 7.5)


def grid_mask(probabilities, threshold):
    """Remove isolated specks and fill small internal gaps within the
    mucosa.
    """
    mask = (probabilities >= threshold).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    keep = stats[:, cv2.CC_STAT_AREA] * GRID_MPP**2 >= 450
    keep[0] = False
    mask = keep[labels]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (~mask).astype(np.uint8), connectivity=8
    )
    fill = stats[:, cv2.CC_STAT_AREA] * GRID_MPP**2 <= 1500
    fill[0] = False
    fill[
        np.unique(
            np.concatenate(
                (labels[0], labels[-1], labels[:, 0], labels[:, -1])
            )
        )
    ] = False
    return mask | fill[labels]


def predict_grid_mask(features, model):
    """Apply the deployed estimator on the analysis grid."""
    if model.backend == "context_unet":
        from .mucosa_context import context_features, context_probability

        probability = context_probability(
            context_features(features), model.forest
        )
    else:
        probability = vote_map(features, model.forest)
    return grid_mask(probability, model.threshold)


def predict_mucosa(rgb, mpp, model=None):
    """Predict a Boolean mucosal mask with the same height and width as
    the input RGB image.
    """
    if not isinstance(model, MucosaModel):
        model = load_mucosa_model(model)
    features = section_features(rgb, mpp)
    mask = predict_grid_mask(features, model)
    h, w = rgb.shape[:2]
    return cv2.resize(
        mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
