"""Fine-tune the last convolutions of an ImageNet encoder on whole IMPC
rings.
"""

from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

from . import impc, transfer

SEED = 620712
UPDATES = 300
BATCH = 12


def ring_view(rgb):
    """Use the same color correction, imprint removal and orientation as
    other candidates.
    """
    frame, _, _ = impc.corrected_frame(rgb)
    return impc._square(frame, 224)


def build(weights_path=transfer.WEIGHT_FILE):
    """Create the whole-ring regressor with the final encoder layers
    trainable.
    """
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    backbone = transfer.load_encoder(weights_path)
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= len(backbone.layers) - 22 and not isinstance(
            layer, tf.keras.layers.BatchNormalization
        )
    inputs = tf.keras.Input((224, 224, 3))
    x = backbone(inputs, training=False)
    y = tf.keras.layers.Dense(1, activation="sigmoid", name="epithelial_head")(
        x
    )
    grade = tf.keras.layers.Rescaling(3.0, name="original_scale")(y)
    net = tf.keras.Model(inputs, grade)
    net.compile(
        optimizer=tf.keras.optimizers.Adam(0.0002),
        loss=tf.keras.losses.Huber(0.5),
    )
    return net


def fit(views, y, ids, stop_time=None):
    """Sample mice uniformly, then one source photo from each chosen mouse."""
    net = build()
    rng = np.random.default_rng(SEED)
    groups = {i: np.flatnonzero(ids == i) for i in np.unique(ids)}
    order = list(groups)
    for step in range(UPDATES):
        if stop_time is not None:
            from datetime import datetime, timezone

            if datetime.now(timezone.utc) >= stop_time:
                raise TimeoutError(
                    "Predeclared wall-clock deadline reached for "
                    "whole-image candidate."
                )
        picks = [
            rng.choice(groups[order[k]])
            for k in rng.integers(0, len(order), size=BATCH)
        ]
        batch = []
        for i in picks:
            image = np.rot90(views[i], rng.integers(4))
            if rng.random() < 0.5:
                image = image[:, ::-1]
            gains = rng.uniform(0.95, 1.05, (1, 1, 3))
            batch.append(np.clip(image.astype(np.float32) * gains, 0, 255))
        net.train_on_batch(
            np.asarray(batch, np.float32), y[picks].astype(np.float32)[:, None]
        )
        if (step + 1) % 60 == 0:
            print(
                "Whole-ring image adaptation",
                step + 1,
                "/",
                UPDATES,
                flush=True,
            )
    return net


def estimate(net, views):
    """Return continuous epithelial scores in the input order using batches."""
    return np.concatenate(
        [
            net(views[i : i + 12].astype(np.float32), training=False)
            .numpy()
            .ravel()
            for i in range(0, len(views), 12)
        ]
    ).astype(float)


def save_delta(net, path):
    """Store only the locally learned tensors; the public frozen base is
    fetched separately.
    """
    np.savez_compressed(
        path,
        **{f"w{i}": v.numpy() for i, v in enumerate(net.trainable_weights)},
    )
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=2)
def load_delta(path, sha):
    """Verify and restore the fitted tensors onto the frozen base encoder."""
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(
            "IMPC whole-ring convolutional update checksum mismatch."
        )
    net = build(path.parent / "mobilenet_v3_small_imagenet.h5")
    with np.load(path, allow_pickle=False) as data:
        if len(data.files) != len(net.trainable_weights):
            raise ValueError("Unexpected number of fine-tuned tensors.")
        for i, var in enumerate(net.trainable_weights):
            v = data[f"w{i}"]
            if tuple(v.shape) != tuple(var.shape):
                raise ValueError("IMPC fine-tuned tensor shape mismatch.")
            var.assign(v)
    return net
