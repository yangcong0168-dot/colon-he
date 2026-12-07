"""Spatially contextual mucosal segmentation with a small TensorFlow
encoder–decoder.
"""

from pathlib import Path

import cv2
import numpy as np

from .mucosa import GRID_MPP


def context_features(features):
    """Augment stain/texture context with distances to exterior and
    enclosed pale spaces.
    """
    tissue = (features[:, :, :3].mean(axis=2) > 0.075).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(tissue, cv2.MORPH_CLOSE, kernel)
    clear = (closed == 0).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        clear, connectivity=8
    )
    border = np.unique(
        np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    )
    outer_flags = np.zeros(len(stats), bool)
    outer_flags[border] = True
    outer_flags[0] = False
    inner_flags = (
        stats[:, cv2.CC_STAT_AREA] * GRID_MPP**2 >= 5000
    ) & ~outer_flags
    inner_flags[0] = False

    def distance_to(flags):
        """Return capped distances to the selected regions of clear glass."""
        if not flags.any():
            return np.ones(clear.shape, np.float32)
        dist = cv2.distanceTransform(
            (~flags[labels]).astype(np.uint8), cv2.DIST_L2, 5
        )
        return np.minimum(dist * GRID_MPP / 250, 1)

    return np.ascontiguousarray(
        np.dstack(
            (
                features[:, :, [0, 1, 2, 5, 17, 24]],
                distance_to(outer_flags),
                distance_to(inner_flags),
            )
        ),
        dtype=np.float32,
    )


def build_network(name="mucosa_context"):
    """Construct the fixed eight-channel U-Net; weights are initialized
    independently.
    """
    import tensorflow as tf

    layers = tf.keras.layers

    def block(x, width):
        """Apply two convolution, batch-normalization, and ReLU stages."""
        for _ in range(2):
            x = layers.Conv2D(
                width,
                3,
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
            )(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        return x

    inputs = layers.Input(shape=(None, None, 8))
    x = inputs
    skips = []
    for width in (12, 20, 28, 40):
        x = block(x, width)
        skips.append(x)
        x = layers.MaxPooling2D(2)(x)
    x = block(x, 56)
    for width, skip in zip((40, 28, 20, 12), reversed(skips)):
        x = layers.UpSampling2D(2, interpolation="bilinear")(x)
        x = layers.Concatenate()([x, skip])
        x = block(x, width)
    output = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return tf.keras.Model(inputs, output, name=name)


def save_network(model, path):
    """Save just the numeric arrays, using a version-independent plain NPZ."""
    np.savez_compressed(Path(path), *model.get_weights())


def load_network(path):
    """Restore the ordered weight arrays into the mucosal segmentation
    network.
    """
    model = build_network()
    with np.load(path, allow_pickle=False) as data:
        arrays = [data[f"arr_{n}"] for n in range(len(data.files))]
    model.set_weights(arrays)
    return model


def context_probability(channels, model):
    """Predict adjoining tile interiors using reflected context outside
    image boundaries.
    """
    h, w = channels.shape[:2]
    core, halo = 160, 32
    pady, padx = (-h) % core, (-w) % core
    padded = cv2.copyMakeBorder(
        channels, halo, halo + pady, halo, halo + padx, cv2.BORDER_REFLECT_101
    )
    out = np.empty((h + pady, w + padx), np.float32)
    starts = [
        (y, x)
        for y in range(0, h + pady, core)
        for x in range(0, w + padx, core)
    ]
    for offset in range(0, len(starts), 2):
        chunk = starts[offset : offset + 2]
        patches = np.stack(
            [
                padded[y : y + core + 2 * halo, x : x + core + 2 * halo]
                for y, x in chunk
            ]
        )
        probability = model(patches, training=False).numpy()
        for index, (y, x) in enumerate(chunk):
            out[y : y + core, x : x + core] = probability[
                index, halo : halo + core, halo : halo + core, 0
            ]
    return out[:h, :w]
