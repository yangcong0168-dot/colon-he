"""Correct published Shan crypt probabilities with an H&E residual U-Net."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .glands import gland_scores, load_gland_model

DEFAULT = Path(__file__).resolve().parents[1] / "weights/crypt_residual.json"
METHOD = "dss-refined"


def build_residual_unet():
    """Construct the six-channel residual U-Net used during calibration."""
    import tensorflow as tf
    from tensorflow.keras import layers

    def convolve(inputs, count):
        """Apply two spatial convolutions at one feature scale."""
        value = layers.Conv2D(count, 3, padding="same", activation="swish")(
            inputs
        )
        return layers.Conv2D(count, 3, padding="same", activation="swish")(
            value
        )

    def upsample(value, skip, count):
        """Upsample and concatenate the encoder's matching feature map."""
        merged = layers.Concatenate()([layers.UpSampling2D(2)(value), skip])
        return convolve(merged, count)

    source = tf.keras.Input((None, None, 6))
    value = layers.Rescaling(1 / 127.5, -1)(source)
    a = convolve(value, 8)
    b = convolve(layers.AveragePooling2D(2)(a), 14)
    c = convolve(layers.AveragePooling2D(2)(b), 20)
    d = convolve(layers.AveragePooling2D(2)(c), 28)
    value = upsample(upsample(upsample(d, c, 20), b, 14), a, 8)
    correction = layers.Conv2D(
        1, 1, kernel_initializer="zeros", bias_initializer="zeros"
    )(value)
    return tf.keras.Model(source, correction)


@lru_cache(maxsize=2)
def load_residual_unet(weights, sha256):
    """Load the fitted numerical parameters from a non-pickled NPZ."""
    with Path(weights).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError("Residual crypt model checksum mismatch.")
    model = build_residual_unet()
    with np.load(Path(weights), allow_pickle=False) as data:
        model.set_weights([data[f"arr_{i}"] for i in range(len(data.files))])
    return model


def _pack(rgb, scores, mpp):
    """Construct H&E, U-Net confidence, context and distance at 1 µm/px."""
    if rgb.dtype != np.uint8 or scores.dtype != np.uint8:
        raise ValueError("H&E and Shan scores must be unsigned 8-bit.")
    if rgb.shape != (*scores.shape, 3) or scores.ndim != 2:
        raise ValueError("Shan probabilities must align with the RGB slide.")
    if not np.isfinite(mpp) or mpp <= 0:
        raise ValueError("A positive pixel calibration is required.")
    h, w = scores.shape
    dims = (max(1, round(w * mpp)), max(1, round(h * mpp)))
    method = cv2.INTER_AREA if mpp < 1 else cv2.INTER_LINEAR
    rgb_work = cv2.resize(rgb, dims, interpolation=method)
    score = cv2.resize(scores, dims, interpolation=method)
    smooth = cv2.GaussianBlur(score, (0, 0), 10)
    mask = (score > 127).astype(np.uint8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    dist -= cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    signed = np.clip(128 + 4 * dist, 0, 255).astype(np.uint8)
    return np.dstack((rgb_work, score, smooth, signed))


def _residual_field(model, image):
    """Blend a checkpoint's bounded logit correction across the full image."""
    h, w = image.shape[:2]
    size, edge = 192, 32
    extra_h, extra_w = (-h) % size, (-w) % size
    padded = cv2.copyMakeBorder(
        image,
        edge,
        edge + extra_h,
        edge,
        edge + extra_w,
        cv2.BORDER_REFLECT_101,
    )
    field = np.empty((h + extra_h, w + extra_w), np.float32)
    positions = [(i, j) for i in range(0, h, size) for j in range(0, w, size)]
    tile = size + 2 * edge
    for offset in range(0, len(positions), 4):
        batch = positions[offset : offset + 4]
        values = np.stack(
            [padded[i : i + tile, j : j + tile] for i, j in batch]
        )
        logits = model(values.astype(np.float32), training=False).numpy()
        for raw, (i, j) in zip(logits, batch):
            center = raw[edge : edge + size, edge : edge + size, 0]
            field[i : i + size, j : j + size] = 6 * np.tanh(center / 6)
    return field[:h, :w]


def _refine_logits(rgb, scores, mpp, model):
    """Calculate calibrated crypt logits aligned to the native input pixels."""
    correction = _residual_field(model, _pack(rgb, scores, mpp))
    h, w = scores.shape
    native = cv2.resize(correction, (w, h), interpolation=cv2.INTER_LINEAR)
    prior = (np.arange(256, dtype=np.float32) + 3.0) / 261.0
    base_logits = np.log(prior) - np.log1p(-prior)
    for top in range(0, h, 256):
        rows = slice(top, top + 256)
        native[rows] += base_logits[scores[rows]]
    return native


def _settings(manifest):
    """Read the checkpoint identity and its validation-selected threshold."""
    path = Path(manifest)
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("version") != "shan_crypt_residual_v1":
        raise ValueError("Unrecognized residual crypt model manifest.")
    threshold = float(spec["threshold"])
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be strictly between zero and one.")
    model = load_residual_unet(path.parent / spec["weights"], spec["sha256"])
    return model, threshold


def predict_crypt_scores(rgb, scores, mpp, manifest=DEFAULT):
    """Return calibrated float probabilities at native image resolution."""
    model, _ = _settings(manifest)
    logits = _refine_logits(rgb, scores, mpp, model)
    return 1.0 / (1.0 + np.exp(-logits))


def predict_crypt_mask(rgb, scores, mpp, manifest=DEFAULT):
    """Return crypt pixels from RGB and aligned uint8 Shan probabilities."""
    model, threshold = _settings(manifest)
    logits = _refine_logits(rgb, scores, mpp, model)
    return logits > np.log(threshold) - np.log1p(-threshold)


@lru_cache(maxsize=2)
def _published_unet(weights):
    """Load the checked published base network once per weight directory."""
    return load_gland_model(weights / "gland_unet.hdf5")


def segment_crypts(rgb, mpp, mucosa, weights=None):
    """Segment a native-color H&E image on its aligned predicted mucosa."""
    if mucosa.shape != rgb.shape[:2] or mucosa.dtype != np.bool_:
        raise ValueError("Expected a Boolean mucosa mask aligned to the H&E.")
    if not np.any(mucosa):
        return np.zeros_like(mucosa)
    folder = Path(weights or DEFAULT.parent).resolve()
    scores = gland_scores(rgb, _published_unet(folder))
    return (
        predict_crypt_mask(rgb, scores, mpp, folder / "crypt_residual.json")
        & mucosa
    )
