"""Fit an independent crypt U-Net on annotated mucosa and compare on fixed
development mice.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.crypt_challenger import (
    TARGET_MPP,
    THRESHOLD,
    VERSION,
    build_network,
    crypt_challenger_scores,
    crypt_features,
    load_crypt_challenger_model,
    whitepoint,
    working_rgb,
)
from colon_he.mucosa_context import save_network
from train_mucosa import SOURCE_MPP, animal_macro, samples, write_rows


SEED = 317021
PATCH, BATCH, STEPS = 192, 4, 1800
SHAN_VALIDATION = 0.8883293092470776
MIN_GAIN = 0.015


def raw_section(folder):
    """Read the tissue image and its aligned manual crypt and mucosa masks."""
    with Image.open(folder / "crop.png") as f:
        rgb = np.asarray(f.convert("RGB"))
    with Image.open(folder / "gland_mask.png") as f:
        glands = np.asarray(f.convert("L")) > 127
    with Image.open(folder / "mucosa_mask.png") as f:
        mucosa = np.asarray(f.convert("L")) > 127
    if (
        glands.shape != mucosa.shape
        or glands.shape != rgb.shape[:2]
        or not mucosa.any()
    ):
        raise ValueError(
            (
                "Expected aligned gland and mucosal masks and a positive "
                f"mucosa region in {folder.name}."
            )
        )
    return rgb, glands, mucosa


def training_sections(data, splits, allowed_mice=None):
    """Group annotated sections by mouse within the permitted partitions."""
    by_mouse = {}
    sampling_rng = np.random.default_rng(SEED)
    for split in splits:
        for mouse, folder in samples(data, split):
            if allowed_mice is not None and mouse not in allowed_mice:
                continue
            original, gland, mucosa = raw_section(folder)
            small = working_rgb(original, SOURCE_MPP)
            del original
            h, w = small.shape[:2]
            size = (w, h)
            m = cv2.resize(
                mucosa.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
            )
            g = (
                cv2.resize(
                    gland.astype(np.uint8),
                    size,
                    interpolation=cv2.INTER_NEAREST,
                )
                & m
            )
            del gland, mucosa
            edge = (
                cv2.morphologyEx(
                    g, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)
                )
                & m
            )
            centers = []
            for region in (g, edge, m & (1 - g)):
                indices = np.flatnonzero(region)
                if len(indices) > 35000:
                    indices = sampling_rng.choice(
                        indices, 35000, replace=False
                    )
                centers.append(indices)
            p = PATCH
            image = cv2.copyMakeBorder(
                small, p, p, p, p, cv2.BORDER_REFLECT_101
            )
            ref = cv2.copyMakeBorder(
                np.stack((g, m), axis=-1), p, p, p, p, cv2.BORDER_REFLECT_101
            )
            by_mouse.setdefault(mouse, []).append(
                (image, ref, whitepoint(small), w, centers)
            )
    return by_mouse


def get_batch(by_mouse, rng):
    """Sample tissue crops and reference masks with balanced mouse
    selection.
    """
    mice = sorted(by_mouse)
    images, labels, known, weights = [], [], [], []
    for _ in range(BATCH):
        mouse = mice[rng.integers(len(mice))]
        material = by_mouse[mouse]
        image, ref, white, w, centers = material[rng.integers(len(material))]
        group = rng.choice(3, p=(0.35, 0.35, 0.30))
        ids = centers[group]
        if not ids.size:
            ids = next(indices for indices in centers if indices.size)
        y, x = divmod(int(rng.choice(ids)), w)
        side = round(PATCH * rng.uniform(0.82, 1.18))
        y0 = y + PATCH - side // 2 + int(rng.integers(-15, 16))
        x0 = x + PATCH - side // 2 + int(rng.integers(-15, 16))
        window = np.s_[y0 : y0 + side, x0 : x0 + side]
        size = (PATCH, PATCH)
        patch = cv2.resize(image[window], size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(ref[window], size, interpolation=cv2.INTER_NEAREST)
        # Small-angle and quadrant rotations avoid dependence on the crypt
        # axis.
        angle = int(rng.integers(4)) * 90 + rng.uniform(-18, 18)
        center = ((PATCH - 1) / 2, (PATCH - 1) / 2)
        affine = cv2.getRotationMatrix2D(center, angle, 1)
        patch = cv2.warpAffine(
            patch,
            affine,
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        mask = cv2.warpAffine(
            mask,
            affine,
            size,
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if rng.random() < 0.5:
            patch, mask = patch[:, ::-1], mask[:, ::-1]
        if rng.random() < 0.20:
            patch = cv2.GaussianBlur(patch, (3, 3), rng.uniform(0.4, 0.9))
        gland, mucosa = mask[:, :, 0], mask[:, :, 1]
        boundary = cv2.morphologyEx(
            gland, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)
        )
        images.append(crypt_features(patch, white, rng))
        labels.append(gland)
        known.append(mucosa)
        weights.append(1 + boundary)
    return tuple(
        np.stack(values).astype(np.float32, copy=False)
        for values in (images, labels, known, weights)
    )


def train_model(data, steps=STEPS):
    """Train the independent crypt U-Net on annotated development sections."""
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = build_network("independent_crypt_unet")
    optimizer = tf.keras.optimizers.Adam(
        tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=0.0015, decay_steps=steps, alpha=0.10
        )
    )

    inputs = tf.TensorSpec((BATCH, PATCH, PATCH, 8), tf.float32)
    supervision = tf.TensorSpec((BATCH, PATCH, PATCH), tf.float32)

    @tf.function(
        input_signature=[inputs, supervision, supervision, supervision]
    )
    def update(x, y, valid, weight):
        """Take one gradient step on masked and weighted segmentation
        targets.
        """
        with tf.GradientTape() as tape:
            p = net(x, training=True)[:, :, :, 0]
            safe = tf.clip_by_value(p, 1e-6, 1 - 1e-6)
            pixel_loss = -y * tf.math.log(safe) - (1 - y) * tf.math.log1p(
                -safe
            )
            ce = tf.reduce_sum(pixel_loss * valid * weight) / tf.maximum(
                1.0, tf.reduce_sum(valid * weight)
            )
            numerator = 2 * tf.reduce_sum(y * p * valid, axis=(1, 2)) + 1
            denominator = tf.reduce_sum((y + p) * valid, axis=(1, 2)) + 1
            loss = ce + 1 - tf.reduce_mean(numerator / denominator)
        gradients = tape.gradient(loss, net.trainable_variables)
        optimizer.apply_gradients(zip(gradients, net.trainable_variables))
        return loss

    begin = time.monotonic()
    for step in range(1, steps + 1):
        loss = update(*get_batch(data, rng))
        if step in (1, 20, steps) or step % 200 == 0:
            print(
                (
                    f"step {step}/{steps}, loss {float(loss):.4f}, elapsed "
                    f"{time.monotonic() - begin:.0f}s"
                ),
                flush=True,
            )
    return net


def measure(net, folder, mouse, split):
    """Measure crypt segmentation against the reference mask for one
    section.
    """
    rgb, glands, mucosa = raw_section(folder)
    predicted = (
        crypt_challenger_scores(rgb, net, SOURCE_MPP) > THRESHOLD
    ) & mucosa
    target = glands & mucosa
    tp = int(np.count_nonzero(predicted & target))
    ref, pred, n = int(target.sum()), int(predicted.sum()), int(mucosa.sum())
    return dict(
        mouse_id=mouse,
        sample_id=folder.name,
        split=split,
        manual_mucosa_pixels=n,
        true_positive=tp,
        false_positive=pred - tp,
        false_negative=ref - tp,
        reference_gland_pixels=ref,
        predicted_gland_pixels=pred,
        dice=2 * tp / (ref + pred) if ref + pred else 1.0,
        iou=tp / (ref + pred - tp) if ref + pred else 1.0,
        sensitivity=tp / ref if ref else None,
        precision=tp / pred if pred else None,
        crypt_fraction_error_pp=100 * (pred - ref) / n,
    )


def measure_split(net, data, split):
    """Evaluate the frozen network on every section in one partition."""
    rows = []
    for mouse, folder in samples(data, split):
        row = measure(net, folder, mouse, split)
        rows.append(row)
        print(f"{folder.name}: {split} Dice {row['dice']:.4f}", flush=True)
    return rows


def summarize_mice(rows):
    """Weight each recorded section equally within its animal."""
    summaries = []
    for mouse in sorted({row["mouse_id"] for row in rows}):
        sections = [row for row in rows if row["mouse_id"] == mouse]
        means = {}
        for key in (
            "dice",
            "iou",
            "sensitivity",
            "precision",
            "crypt_fraction_error_pp",
        ):
            values = [row[key] for row in sections if row[key] is not None]
            means[f"mean_section_{key}"] = (
                float(np.mean(values)) if values else None
            )
        area_mae = float(
            np.mean([abs(row["crypt_fraction_error_pp"]) for row in sections])
        )
        summaries.append(
            dict(
                mouse_id=mouse,
                n_sections=len(sections),
                **means,
                mean_absolute_section_crypt_fraction_error_pp=area_mae,
            )
        )
    return summaries


def write_measurements(directory, partition, rows):
    """Save section-level segmentation results for the named partition."""
    directory.mkdir(parents=True, exist_ok=True)
    write_rows(directory / f"crypt_challenger_{partition}_sections.csv", rows)
    write_rows(
        directory / f"crypt_challenger_{partition}_mice.csv",
        summarize_mice(rows),
    )


def fit(args):
    """Fit the challenger and record validation results and model
    parameters.
    """
    print(
        "Training independent crypt U-Net on mice 002, 005 and 016", flush=True
    )
    train = training_sections(args.data, ("train",))
    net = train_model(train)
    rows = measure_split(net, args.data, "val")
    macro = animal_macro(rows)
    write_measurements(args.reports, "validation", rows)
    selection = dict(
        shan_validation_mouse_macro_dice=SHAN_VALIDATION,
        independent_validation_mouse_macro_dice=macro,
        required_gain=MIN_GAIN,
        selected_backend="independent_unet"
        if macro >= SHAN_VALIDATION + MIN_GAIN
        else "shan",
    )
    report = args.reports / "crypt_challenger_selection.json"
    report.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selection, indent=2), flush=True)
    del net
    train.update(training_sections(args.data, ("val",)))
    print(
        "Refitting for final comparison on all five development mice",
        flush=True,
    )
    final = train_model(train)
    args.weights.mkdir(parents=True, exist_ok=True)
    path = args.weights / "crypt_challenger.npz"
    save_network(final, path)
    spec = dict(
        version=VERSION,
        grid_mpp=TARGET_MPP,
        weights=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        score_threshold=THRESHOLD,
        seed=SEED,
        batches=STEPS,
        refit_mice=sorted(train),
        **selection,
    )
    (args.weights / "crypt_challenger.json").write_text(
        json.dumps(spec, indent=2) + "\n", encoding="utf-8"
    )
    print("Frozen independent crypt model", spec["sha256"], flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "evaluate"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=root / "weights")
    parser.add_argument("--reports", type=Path, default=root / "reports")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    tf.config.threading.set_intra_op_parallelism_threads(max(1, args.threads))
    tf.config.threading.set_inter_op_parallelism_threads(1)
    if args.command == "fit":
        fit(args)
    else:
        net = load_crypt_challenger_model(
            args.weights / "crypt_challenger.json"
        )
        rows = measure_split(net, args.data, "test")
        write_measurements(args.reports, "test", rows)
        print(
            f"Independent crypt test mouse-macro Dice {animal_macro(rows):.4f}"
        )
