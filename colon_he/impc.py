"""Scale-independent features for the IMPC/Sanger epithelial-injury
endpoint.

The source photography includes almost complete mouse colon
cross-sections and cropped rings. The frozen image encoder sees only
standardized RGB tissue views.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .severity import predict_scores

FEATURE_VERSION = "impc-ring-global-local-v1"
EMBEDDING_SIZE = 576
MAX_SIDE = 896


def imread(path):
    """Load native orientation; JPEG reduction avoids decoding unused
    resolution.
    """
    from PIL import ImageOps

    with Image.open(path) as im:
        if im.format == "JPEG":
            im.draft("RGB", (MAX_SIDE, MAX_SIDE))
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def corrected_frame(rgb):
    """Normalize the glass color and return the frame, tissue mask, and
    density.
    """
    h, w = rgb.shape[:2]
    ratio = MAX_SIDE / max(h, w)
    size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    img = cv2.resize(
        rgb,
        size,
        interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR,
    )
    # Estimate the glass/illumination from bright pixels; channel-wise
    # correction
    # removes the characteristic red microscope background before any features.
    sample = img[::3, ::3].reshape(-1, 3)
    bright = np.quantile(sample.mean(axis=1), 0.92)
    white = np.maximum(
        65, np.median(sample[sample.mean(axis=1) >= bright], axis=0)
    )
    frame = np.clip(img.astype(np.float32) * (248 / white), 0, 255).astype(
        np.uint8
    )
    h, w = frame.shape[:2]
    frame[round(0.87 * h) :, round(0.79 * w) :] = 248
    density = -np.log(
        (np.minimum(frame, 248).astype(np.float32) + 1) / 249
    ).mean(axis=2)
    tissue = density > 0.115
    if np.count_nonzero(tissue) < 0.015 * tissue.size:
        raise ValueError("Insufficient stained tissue in this ring.")
    return frame, tissue, density


def _square(frame, edge):
    """Pad a rectangular RGB field with glass color and resize to a square."""
    h, w = frame.shape[:2]
    long = max(w, h)
    padded = np.full((long, long, 3), 248, np.uint8)
    x, y = (long - w) // 2, (long - h) // 2
    padded[y : y + h, x : x + w] = frame
    return cv2.resize(padded, (edge, edge), interpolation=cv2.INTER_AREA)


def _patches(frame, tissue, width, maximum):
    """Sample tissue patches around the centroid for the local image
    encoder.
    """
    h, w = tissue.shape
    width = min(width, h, w)
    yy, xx = np.nonzero(tissue)
    center_y, center_x = yy.mean(), xx.mean()

    def starts(n):
        """Include both edges when placing overlapping candidate patches."""
        return sorted(
            set(range(0, n - width + 1, max(1, width // 2))) | {n - width}
        )

    possible = []
    for y in starts(h):
        for x in starts(w):
            if tissue[y : y + width, x : x + width].mean() >= 0.25:
                possible.append(
                    (
                        np.arctan2(
                            y + width / 2 - center_y, x + width / 2 - center_x
                        ),
                        y,
                        x,
                    )
                )
    possible.sort()
    if not possible:
        return [_square(frame, 224)]
    chosen = (
        np.linspace(0, len(possible) - 1, min(maximum, len(possible)))
        .round()
        .astype(int)
    )
    return [
        cv2.resize(
            frame[y : y + width, x : x + width],
            (224, 224),
            interpolation=cv2.INTER_AREA,
        )
        for _, y, x in (possible[i] for i in chosen)
    ]


def texture(frame, tissue, density):
    """Morphology and stain summaries on the ring-relative grid."""
    od = -np.log((np.minimum(frame, 248).astype(np.float32) + 1) / 249)
    dx = cv2.Sobel(density, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(density, cv2.CV_32F, 0, 1)
    grad = np.hypot(dx, dy)
    h, w = tissue.shape
    stats = []
    for y in range(0, h, 56):
        for x in range(0, w, 56):
            box = np.s_[y : y + 56, x : x + 56]
            keep = tissue[box]
            if keep.sum() < 200:
                continue
            optical = od[box][keep]
            d = density[box][keep]
            g = grad[box][keep]
            cov = np.mean(dx[box][keep] * dy[box][keep])
            xx = np.mean(dx[box][keep] ** 2)
            yy = np.mean(dy[box][keep] ** 2)
            alignment = np.hypot(xx - yy, 2 * cov) / (xx + yy + 1e-6)
            stats.append(
                [
                    keep.mean(),
                    d.mean(),
                    d.std(),
                    np.mean(d > 0.75),
                    np.mean(optical[:, 0] - optical[:, 2]),
                    np.mean(optical[:, 1] - optical[:, 2]),
                    g.mean(),
                    np.percentile(g, 90),
                    alignment,
                ]
            )
    if not stats:
        raise ValueError("Insufficient tissue-rich fields for IMPC grading.")
    return np.r_[
        tissue.mean(),
        np.quantile(stats, [0.1, 0.25, 0.5, 0.75, 0.9], axis=0).reshape(-1),
    ]


def feature_blocks(rgb, encoder):
    """Return interpretable texture, global and two pooled tissue feature
    blocks.
    """
    frame, tissue, density = corrected_frame(rgb)
    small = _patches(frame, tissue, 224, 8)
    large = _patches(frame, tissue, 448, 4)
    patches = [_square(frame, 224), *small, *large]
    embeddings = encoder(
        np.stack(patches).astype(np.float32), training=False
    ).numpy()
    global_view = embeddings[0]
    local = np.r_[
        embeddings[1 : 1 + len(small)].mean(0),
        embeddings[1 + len(small) :].mean(0),
    ]
    return texture(frame, tissue, density), global_view, local


def combine(blocks, feature_set):
    """Assemble the selected feature blocks in their training column order."""
    hand, whole, local = blocks
    if feature_set == "texture":
        return hand
    if feature_set == "global":
        return whole
    if feature_set == "multiscale":
        return np.r_[whole, local, hand]
    raise ValueError("Unrecognized IMPC feature set.")


def model_scores(matrix, model):
    """Run any locked IMPC predictor using bounded native numerical
    operations.
    """
    if model["kind"] != "ordinal_neural":
        return predict_scores(matrix, model)
    from scipy.special import expit

    x = np.clip(
        (np.atleast_2d(matrix) - model["center"]) / model["scale"], -6, 6
    )
    layer = np.tanh(
        x @ np.asarray(model["hidden"]) + np.asarray(model["hidden_bias"])
    )
    axis = layer @ np.asarray(model["axis"]) + np.asarray(model["axis_bias"])
    return expit(axis - np.array([-1.0, 0.0, 1.0])).sum(axis=1)


def predict(rgb, model_path, encoder):
    """Return the original-scale estimate and its declared reference unit."""
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    if model["feature_version"] != FEATURE_VERSION:
        raise ValueError("IMPC feature extractor and model versions differ.")
    if model["kind"] == "fine_tuned_ring":
        from . import impc_finetune

        net = impc_finetune.load_delta(
            Path(model_path).parent / model["delta_file"],
            model["delta_sha256"],
        )
        score = float(
            impc_finetune.estimate(net, impc_finetune.ring_view(rgb)[None])[0]
        )
    else:
        x = combine(feature_blocks(rgb, encoder), model["feature_set"])
        score = float(np.clip(model_scores(x, model)[0], 0, 3))
    return {
        "score": score,
        "grade": int(np.floor(score + 0.5))
        if model["release_eligible"]
        else None,
        "scale": [0, 3],
        "endpoint": model["reference_endpoint"],
        "status": model["status"],
    }
