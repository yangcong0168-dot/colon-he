"""Train the one prespecified context challenger and optionally promote it
after development validation.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "1")
import cv2
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.mucosa import FEATURE_VERSION, GRID_MPP, grid_mask
from colon_he.mucosa_context import (
    build_network,
    context_features,
    context_probability,
    save_network,
)
from train_mucosa import (
    animal_macro,
    compare,
    load_section,
    samples,
    write_rows,
)

SEED = 98117
STEPS = 850
PATCH = 160
BATCH = 4
THRESHOLD = 0.50
MIN_GAIN = 0.020


def training_sections(data, splits):
    """Organize annotated tissue grids by mouse and eligible partition."""
    by_mouse = {}
    for split in splits:
        for mouse, folder in samples(data, split):
            features, reference = load_section(folder)
            channels = context_features(features)
            h, w = channels.shape[:2]
            mask = cv2.resize(
                reference.astype(np.uint8),
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )
            del reference, features
            boundary = cv2.morphologyEx(
                mask, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)
            )
            stained = channels[:, :, :3].mean(axis=2) > 0.075
            centers = (
                np.flatnonzero(mask),
                np.flatnonzero(boundary),
                np.flatnonzero(stained & ~mask.astype(bool)),
            )
            # The padded context also supports a random zoom before resizing.
            p = PATCH
            padded = cv2.copyMakeBorder(
                channels, p, p, p, p, cv2.BORDER_REFLECT_101
            )
            target = cv2.copyMakeBorder(
                mask, p, p, p, p, cv2.BORDER_REFLECT_101
            )
            by_mouse.setdefault(mouse, []).append(
                (padded, target, h, w, centers)
            )
    return by_mouse


def batch(by_mouse, rng):
    """Draw paired training crops from the eligible mice and annotations."""
    images, masks = [], []
    mice = sorted(by_mouse)
    for _ in range(BATCH):
        mouse = mice[rng.integers(len(mice))]
        sections = by_mouse[mouse]
        section, target, h, w, centers = sections[rng.integers(len(sections))]
        group = rng.choice(4, p=(0.35, 0.25, 0.25, 0.15))
        if group == 3 or not centers[group].size:
            pixel = int(rng.integers(h * w))
        else:
            pixel = int(rng.choice(centers[group]))
        y, x = divmod(pixel, w)
        side = round(PATCH * rng.uniform(0.80, 1.20))
        y0 = y + PATCH - side // 2 + int(rng.integers(-14, 15))
        x0 = x + PATCH - side // 2 + int(rng.integers(-14, 15))
        image = cv2.resize(
            section[y0 : y0 + side, x0 : x0 + side],
            (PATCH, PATCH),
            interpolation=cv2.INTER_LINEAR,
        )
        label = cv2.resize(
            target[y0 : y0 + side, x0 : x0 + side],
            (PATCH, PATCH),
            interpolation=cv2.INTER_NEAREST,
        )
        image[:, :, :3] *= rng.uniform(0.82, 1.18, size=3) * rng.uniform(
            0.85, 1.15
        )
        image[:, :, :3] = np.maximum(
            0, image[:, :, :3] + rng.uniform(-0.015, 0.015, size=3)
        )
        for channel in (3, 5):
            image[:, :, channel] = np.clip(
                image[:, :, channel] * rng.uniform(0.8, 1.2), 0, 1
            )
        if rng.random() < 0.20:
            image[:, :, 6:] = 1
        rotations = int(rng.integers(4))
        image, label = np.rot90(image, rotations), np.rot90(label, rotations)
        if rng.random() < 0.5:
            image, label = image[:, ::-1], label[:, ::-1]
        images.append(image)
        masks.append(label[:, :, None])
    return np.stack(images), np.stack(masks).astype(np.float32)


def train_net(by_mouse):
    """Fit the spatial mucosa network on augmented training crops."""
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = build_network()
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        1.5e-3, STEPS, alpha=0.10
    )
    optimizer = tf.keras.optimizers.Adam(schedule)

    @tf.function(
        input_signature=[
            tf.TensorSpec((BATCH, PATCH, PATCH, 8), tf.float32),
            tf.TensorSpec((BATCH, PATCH, PATCH, 1), tf.float32),
        ]
    )
    def update(x, y):
        """Update mucosa model weights using pixel cross-entropy and Dice."""
        with tf.GradientTape() as tape:
            prob = net(x, training=True)
            ce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y, prob))
            numerator = 2 * tf.reduce_sum(y * prob, axis=(1, 2, 3)) + 1
            denominator = tf.reduce_sum(y + prob, axis=(1, 2, 3)) + 1
            loss = ce + 1 - tf.reduce_mean(numerator / denominator)
        optimizer.apply_gradients(
            zip(
                tape.gradient(loss, net.trainable_variables),
                net.trainable_variables,
            )
        )
        return loss

    since = time.monotonic()
    for i in range(1, STEPS + 1):
        x, y = batch(by_mouse, rng)
        loss = update(x, y)
        if i in (1, 5, 20, STEPS) or i % 100 == 0:
            print(
                (
                    f"step {i}/{STEPS}, loss {float(loss):.4f}, elapsed "
                    f"{time.monotonic() - since:.0f}s"
                ),
                flush=True,
            )
    return net


def develop(args):
    """Fit the candidate network and compare it with the forest baseline."""
    base_manifest = args.weights / "mucosa_model.json"
    baseline = json.loads(base_manifest.read_text(encoding="utf-8"))
    if baseline.get("backend", "rtrees") != "rtrees":
        raise ValueError(
            "Use a directory with the frozen forest baseline manifest."
        )
    print("Fitting candidate on the predefined training sections", flush=True)
    training = training_sections(args.data, ("train",))
    net = train_net(training)
    scores = []
    for mouse, folder in samples(args.data, "val"):
        features, target = load_section(folder)
        mask = grid_mask(
            context_probability(context_features(features), net), THRESHOLD
        )
        score = compare(mask, target, mouse, folder.name, "val")
        scores.append(score)
        print(
            f"{folder.name}: development Dice {score['dice']:.4f}", flush=True
        )
    args.reports.mkdir(parents=True, exist_ok=True)
    write_rows(
        args.reports / "mucosa_challenger_validation_sections.csv", scores
    )
    macro = animal_macro(scores)
    gain = macro - baseline["validation_mouse_macro_dice"]
    decision = "context_unet" if gain >= MIN_GAIN else "rtrees"
    selection = dict(
        baseline_macro_dice=baseline["validation_mouse_macro_dice"],
        challenger_macro_dice=macro,
        gain=gain,
        min_gain=MIN_GAIN,
        deployed_backend=decision,
        development_validation_reused=True,
    )
    (args.reports / "mucosa_challenger_selection.json").write_text(
        json.dumps(selection, indent=2) + "\n"
    )
    print(json.dumps(selection, indent=2), flush=True)
    if decision == "rtrees":
        return

    del net
    extra = training_sections(args.data, ("val",))
    training.update(extra)
    print(
        "Refitting selected context model on all five development mice",
        flush=True,
    )
    net = train_net(training)
    weight_path = args.weights / "mucosa_context.npz"
    save_network(net, weight_path)
    manifest = dict(
        backend="context_unet",
        feature_version=FEATURE_VERSION,
        grid_mpp=GRID_MPP,
        network=weight_path.name,
        network_sha256=hashlib.sha256(weight_path.read_bytes()).hexdigest(),
        vote_threshold=THRESHOLD,
        seed=SEED,
        steps=STEPS,
        validation_mouse_macro_dice=macro,
        refit_mice=sorted(training),
        source=baseline["source"],
    )
    (args.weights / "mucosa_model_rf.json").write_text(
        json.dumps(baseline, indent=2) + "\n"
    )
    tmp = base_manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, base_manifest)
    print("Selected context model ready.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "weights",
    )
    parser.add_argument(
        "--reports",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports",
    )
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    tf.config.threading.set_intra_op_parallelism_threads(max(1, args.threads))
    tf.config.threading.set_inter_op_parallelism_threads(1)
    develop(args)
