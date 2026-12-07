"""Predict study-relative epithelial injury from a calibrated single section.

The published reference is one averaged score per mouse. No treatment, slide
identity, stain labels, manual ROIs or author-generated masks enter the model.
Features are measured independent of either segmentation model.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

FEATURE_VERSION = "tissue-texture-v1"
# Fixed H&E reference directions; optical-density projections are stain
# proxies.
_HE = np.array(
    [[0.650, 0.704, 0.286], [0.072, 0.990, 0.105]], dtype=np.float32
)
_SEPARATE = np.linalg.pinv(_HE).astype(np.float32)
DESCRIPTORS = (
    "nuclear_fraction",
    "pale_fraction",
    "hematoxylin_mean",
    "eosin_mean",
    "local_contrast",
    "neighbor_contrast",
    "entropy",
    "nuclei_per_tissue",
)
FEATURE_NAMES = tuple(
    f"{name}_q{q}" for name in DESCRIPTORS for q in (25, 50, 75)
)


def band(score):
    """Predeclared bands on the published epithelial-change z-score scale."""
    return (
        "lower"
        if score < -0.5
        else ("higher" if score > 0.5 else "intermediate")
    )


def texture_features(rgb, mpp_x=0.5, mpp_y=0.5):
    """Describe the distribution of fixed 128 µm tissue fields over one
    section.
    """
    h, w = rgb.shape[:2]
    size = (max(1, round(w * mpp_x / 2.0)), max(1, round(h * mpp_y / 2.0)))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    od = -np.log((small.astype(np.float32) + 1) / 256)
    stains = od @ _SEPARATE
    he = np.maximum(stains[:, :, 0], 0)
    eo = np.maximum(stains[:, :, 1], 0)
    spread = small.max(2).astype(np.int16) - small.min(2)
    stained = ((od.mean(2) > 0.11) & (spread > 9)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        stained, connectivity=8
    )
    sizes = stats[:, cv2.CC_STAT_AREA].copy()
    sizes[0] = 0
    tissue = (sizes[labels] >= 12).astype(np.uint8)
    # Fill small gaps within tissue, retaining the main central
    # lumen/background.
    tissue = cv2.morphologyEx(
        tissue,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    ).astype(bool)
    if tissue.sum() < 1024:
        raise ValueError(
            "Too little stained tissue for a section-level injury estimate."
        )
    he_image = np.uint8(np.clip(he * 255, 0, 255))
    thr, _ = cv2.threshold(
        he_image[tissue], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    nucleus = (he_image > max(thr, 16)) & tissue
    # One peak per 8 µm neighborhood is used as a texture measure, not a cell
    # count.
    local_peak = (
        he == ndimage.maximum_filter(he, size=5, mode="nearest")
    ) & nucleus
    gradient = np.hypot(
        cv2.Sobel(he, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(he, cv2.CV_32F, 0, 1, ksize=3),
    )
    bins = np.minimum((he_image // 16).astype(np.int16), 15)
    descriptors = []
    for top in range(0, size[1], 64):
        for left in range(0, size[0], 64):
            box = np.s_[top : top + 64, left : left + 64]
            keep = tissue[box]
            if int(keep.sum()) < 1024:
                continue
            hh, ee = he[box][keep], eo[box][keep]
            bb = bins[box]
            histogram = np.bincount(bb[keep], minlength=16).astype(float)
            hist = histogram[histogram > 0] / histogram.sum()
            valid = keep[:, 1:] & keep[:, :-1]
            dv = keep[1:, :] & keep[:-1, :]
            differences = (
                np.square(np.diff(bb, axis=1), dtype=np.float32)[valid].sum()
                + np.square(np.diff(bb, axis=0), dtype=np.float32)[dv].sum()
            )
            descriptors.append(
                (
                    nucleus[box][keep].mean(),
                    (np.maximum(hh, ee) < 0.13).mean(),
                    hh.mean(),
                    ee.mean(),
                    gradient[box][keep].mean(),
                    differences / max(1, int(valid.sum() + dv.sum())),
                    -np.dot(hist, np.log2(hist)),
                    local_peak[box][keep].mean(),
                )
            )
    if len(descriptors) < 3:
        raise ValueError(
            "Fewer than three tissue-rich fields; use a complete "
            "cross-section."
        )
    return np.percentile(descriptors, [25, 50, 75], axis=0).T.reshape(-1), len(
        descriptors
    )


def predict_scores(x, model):
    """Apply the development-fitted numeric model without loading Python
    pickles.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    norm = np.clip(
        (x - np.asarray(model["center"])) / np.asarray(model["scale"]), -6, 6
    )
    if model["kind"] == "mean":
        return np.full(len(x), model["intercept"])
    if model["kind"] == "ridge":
        return model["intercept"] + norm @ np.asarray(model["coef"])
    if model["kind"] == "rbf":
        delta = norm[:, None, :] - np.asarray(model["anchors"])[None, :, :]
        kernel = np.exp(-np.sum(delta**2, axis=2) * model["gamma"])
        return model["intercept"] + kernel @ np.asarray(model["coef"])
    raise ValueError("Unknown severity model.")


def predict_injury(features, model):
    """Report an estimate on its source scale; the reference is mouse-level."""
    score = float(predict_scores(features, model)[0])
    return {
        "endpoint": (
            "Shan mouse-average epithelial-change z-score "
            "estimated from one section"
        ),
        "score_z": score,
        "band": band(score) if model["kind"] != "mean" else None,
        "status": model["deployment_status"],
        "scale": "published cohort, lower < -0.5; higher > 0.5",
        "reference_unit": "mouse",
        "input_unit": "one cross-section",
    }


def image_injury(rgb, mpp_x, mpp_y, model_path, encoder_factory=None):
    """Use exactly the feature extractor selected on the validation mice."""
    from . import transfer

    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    if model["feature_version"] == FEATURE_VERSION and model[
        "feature_names"
    ] == list(FEATURE_NAMES):
        features, count = texture_features(rgb, mpp_x, mpp_y)
    elif model["feature_version"] == transfer.FEATURE_VERSION:
        features, count = transfer.embedding(
            rgb, (encoder_factory or transfer.load_encoder)(), mpp_x, mpp_y
        )
    else:
        raise ValueError("Incompatible injury feature version.")
    return {**predict_injury(features, model), "tissue_fields": count}
