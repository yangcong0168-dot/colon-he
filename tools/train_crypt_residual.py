"""Fit a crypt probability correction using Shan's published RGB and masks.

Run with a prepared manual-data folder. Animals 002 and 083 are excluded
from fitting and threshold selection. The optional atrophy-focused procedure
uses anatomically separated 005_1 regions as documented in its manifest.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import cv2
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.crypt_residual import _pack, build_residual_unet
from colon_he.glands import load_gland_model
from tools.crypt_validation import cached_scores

cv2.setNumThreads(1)
tf.keras.utils.set_random_seed(22406)
RNG = np.random.default_rng(22406)
SIDE = 96
FIT = ["005", "016", "079"]
VALID = ["013", "077"]
TH = np.array([0.40, 0.45, 0.50, 0.55, 0.60, 0.65])
HELD_REGION = {}
ATROPHY_FOCUS = False
DATA = Path()
CACHE = Path()
OUT = Path()


def read(path):
    """Read an 8-bit grayscale research image."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def measures(tp, fp, total):
    """Return Dice, precision and recall from one confusion matrix."""
    return np.array(
        [
            2 * tp / (tp + fp + total),
            tp / (tp + fp) if tp + fp else 0,
            tp / total if total else 0,
        ]
    )


def load(name, labels=False):
    """Load RGB, teacher scores and source masks at the working scale."""
    folder = DATA / ("DSS-2018-28-" + name)
    p = cached_scores(folder, CACHE, load_gland_model)
    img = cv2.cvtColor(cv2.imread(str(folder / "crop.png")), cv2.COLOR_BGR2RGB)
    x = _pack(img, p, 0.5)
    if not labels:
        return (x, p)
    dims = (x.shape[1], x.shape[0])
    gold = (
        cv2.resize(
            read(folder / "gland_mask.png"),
            dims,
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )
    roi = (
        cv2.resize(
            read(folder / "mucosa_mask.png"),
            dims,
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )
    return (x, gold, roi)


def get_patches(name, training=True):
    """Sample colon patches from labelled tissue with a fixed random seed."""
    if ATROPHY_FOCUS and training and name == "005_1":
        return injury_samples(True)
    x, gold, roi = load(name, True)
    y = np.dstack((gold, roi)).astype(np.uint8)
    prior = x[..., 3] > 127
    masks = (
        [roi, roi & (gold | prior), roi & gold & ~prior, roi & prior & ~gold]
        if training
        else [roi]
    )
    pools = [np.flatnonzero(k[::5, ::5]) for k in masks]
    counts = [80, 80, 60, 60] if training else [140]
    xx, yy = ([], [])
    for pool, count in zip(pools, counts):
        if not len(pool):
            continue
        selected = RNG.choice(pool, count, replace=True)
        cy, cx = np.unravel_index(selected, masks[0][::5, ::5].shape)
        for i, j in zip(cy * 5, cx * 5):
            row = np.clip(
                i - SIDE // 2 + (RNG.integers(-12, 13) if training else 0),
                0,
                x.shape[0] - SIDE,
            )
            col = np.clip(
                j - SIDE // 2 + (RNG.integers(-12, 13) if training else 0),
                0,
                x.shape[1] - SIDE,
            )
            xx.append(x[row : row + SIDE, col : col + SIDE].copy())
            yy.append(y[row : row + SIDE, col : col + SIDE].copy())
    return (np.stack(xx), np.stack(yy))


def logit(p):
    """Map quantized Shan probabilities to finite prior log odds."""
    q = (p + 3.0) / 261.0
    return tf.math.log(q) - tf.math.log1p(-q)


def residual(net, x, train):
    """Bound the learned correction to the prior log odds."""
    return 6.0 * tf.math.tanh(net(x, training=train)[..., 0] / 6.0)


def val(net, cases):
    """Measure positive predictive value and overlap per validation mouse."""
    units = VALID
    if ATROPHY_FOCUS:
        if not HELD_REGION:
            HELD_REGION["005_1"] = injury_samples(False)
        cases = {**cases, **HELD_REGION}
        units = ["005", *VALID]
    reports = []
    for mouse in units:
        sections = []
        for name, (x, y) in cases.items():
            if name.split("_")[0] != mouse:
                continue
            totals = np.zeros((len(TH), 3))
            for k in range(0, len(x), 10):
                batch = x[k : k + 10].astype(np.float32)
                pred = tf.math.sigmoid(
                    logit(batch[..., 3]) + residual(net, batch, False)
                ).numpy()
                pred = pred[:, 16:-16, 16:-16]
                gold = y[k : k + 10, 16:-16, 16:-16, 0].astype(bool)
                roi = y[k : k + 10, 16:-16, 16:-16, 1].astype(bool)
                for z, t in enumerate(TH):
                    m = pred > t
                    totals[z] += (
                        np.count_nonzero(roi & m & gold),
                        np.count_nonzero(roi & m & ~gold),
                        np.count_nonzero(roi & gold),
                    )
            sections.append([measures(*w) for w in totals])
        reports.append(np.mean(sections, axis=0))
    return np.mean(reports, axis=0)


def train():
    """Fit residuals and freeze the validation-selected checkpoint."""
    trainx, trainy, cases = ([], [], {})
    for folder in sorted(DATA.glob("DSS-*")):
        name = folder.name.rsplit("-", 1)[-1]
        mouse = name.split("_")[0]
        if mouse in FIT:
            x, y = get_patches(name)
            trainx.append(x)
            trainy.append(y)
        elif mouse in VALID:
            cases[name] = get_patches(name, False)
        else:
            continue
        print("Prepared", name, flush=True)
    x = np.concatenate(trainx)
    y = np.concatenate(trainy)
    del trainx, trainy
    net = build_residual_unet()
    opt = tf.keras.optimizers.Adam(learning_rate=0.0015, clipnorm=2)

    @tf.function
    def step(a, labels):
        """Update the model using the masked loss on one minibatch."""
        gold, roi = (labels[..., 0], labels[..., 1])
        with tf.GradientTape() as tape:
            cor = residual(net, a, True)
            logits = logit(a[..., 3]) + cor
            p = tf.math.sigmoid(logits)
            bce = tf.nn.sigmoid_cross_entropy_with_logits(
                labels=gold, logits=logits
            )
            loss = tf.reduce_sum((bce + 0.002 * cor**2) * roi) / tf.maximum(
                tf.reduce_sum(roi), 1.0
            )
            dice = (2 * tf.reduce_sum(p * gold * roi) + 1.0) / (
                tf.reduce_sum((p + gold) * roi) + 1.0
            )
            loss += 0.35 * (1.0 - dice)
        grads = tape.gradient(loss, net.trainable_weights)
        opt.apply_gradients(zip(grads, net.trainable_weights))
        return loss

    best = -1
    started = time.time()
    for epoch in range(1, 8):
        for _ in range(70):
            take = RNG.integers(len(x), size=8)
            ax = x[take].astype(np.float32)
            ay = y[take].astype(np.float32)
            flip = RNG.integers(8)
            if flip & 1:
                ax, ay = (ax[:, ::-1], ay[:, ::-1])
            if flip & 2:
                ax, ay = (ax[:, :, ::-1], ay[:, :, ::-1])
            if flip & 4:
                ax, ay = (ax.transpose(0, 2, 1, 3), ay.transpose(0, 2, 1, 3))
            ax[..., :3] = np.clip(
                ax[..., :3] * RNG.uniform(0.96, 1.04, size=(8, 1, 1, 3))
                + RNG.uniform(-5, 5, size=(8, 1, 1, 3)),
                0,
                255,
            )
            step(ax, ay)
        report = val(net, cases)
        top = max(report[:, 0])
        i = max(
            (i for i in range(len(TH)) if report[i, 0] > top - 0.0005),
            key=lambda i: report[i, 1],
        )
        performance = report[i, 0]
        print(
            epoch,
            "val",
            report[i],
            "threshold",
            TH[i],
            "secs",
            round(time.time() - started, 1),
            flush=True,
        )
        if performance > best:
            best = performance
            np.savez_compressed(
                OUT / "residual-weights.npz", *net.get_weights()
            )
            record = dict(
                seed=22406,
                training=FIT,
                validation=VALID,
                steps=epoch * 70,
                threshold=float(TH[i]),
                validation_patch_macro=report[i].tolist(),
            )
            (OUT / "residual-lock.json").write_text(
                json.dumps(record, indent=2)
            )


def injury_samples(training):
    """Create 005_1 patches from x-separated regions in its 1 碌m image."""
    name = "005_1"
    image, gold, roi0 = load(name, True)
    path = DATA / ("DSS-2018-28-" + name) / "gland_anno.json"
    polys = [
        np.rint(np.asarray(label["coors"]) / 2.0).astype(np.int32)
        for label in json.loads(path.read_text()).values()
        if label["attr"].lower().startswith("atr")
    ]
    cut_x, margin = (850, 75)
    xx_grid = np.arange(roi0.shape[1])[None, :]
    allowed = (
        xx_grid > cut_x + margin if training else xx_grid < cut_x - margin
    )
    typed = np.zeros(roi0.shape, np.uint8)
    centers = []
    for poly in polys:
        px, py = poly.mean(0)
        if (
            training
            and px >= cut_x + margin
            or (not training and px < cut_x - margin)
        ):
            cv2.fillPoly(typed, [poly], 1)
            centers.append((int(py), int(px)))
    zone = cv2.distanceTransform(1 - typed, cv2.DIST_L2, 3) <= 100
    roi = roi0 & allowed if training else roi0 & allowed & zone
    y = np.dstack((gold, roi)).astype(np.uint8)
    prior = image[..., 3] > 127
    if training:
        masks = [
            roi,
            roi & (gold | prior),
            roi & gold & ~prior,
            roi & prior & ~gold,
            roi & zone & ~gold,
        ]
        counts = [85, 80, 80, 80, 140]
    else:
        masks, counts = ([roi], [220])
    points = []
    for mask, n in zip(masks, counts):
        small = mask[::5, ::5]
        pool = np.flatnonzero(small)
        if len(pool):
            yi, xi = np.unravel_index(RNG.choice(pool, n), small.shape)
            points.extend(zip(yi * 5, xi * 5))
    if training:
        for row, col in centers:
            for _ in range(25):
                points.append(
                    (
                        row + int(RNG.integers(-36, 37)),
                        col + int(RNG.integers(-36, 37)),
                    )
                )
    xbank, ybank = ([], [])
    size = SIDE
    for cy, cx in points:
        row = np.clip(cy - size // 2, 0, image.shape[0] - size)
        col = np.clip(cx - size // 2, 0, image.shape[1] - size)
        xbank.append(image[row : row + size, col : col + size].copy())
        ybank.append(y[row : row + size, col : col + size].copy())
    print(
        "005 typed split",
        "train" if training else "validation",
        len(centers),
        "glands",
        len(points),
        "patches",
        flush=True,
    )
    return (np.stack(xbank), np.stack(ybank))


def write_manifest():
    """Write model metadata and hash the completed checkpoint artifact."""
    settings = json.loads((OUT / "residual-lock.json").read_text())
    settings.update(
        version="shan_crypt_residual_v1",
        weights="crypt_residual.npz",
        grid_mpp=1.0,
        procedure="atrophy_focused" if ATROPHY_FOCUS else "standard",
    )
    if ATROPHY_FOCUS:
        settings["validation"] = ["005_1 left buffered disease region", *VALID]
        settings["split"] = (
            "005_1 x < 775 microns validation, x > 925 microns training."
        )
    weights = OUT / settings["weights"]
    (OUT / "residual-weights.npz").replace(weights)
    with weights.open("rb") as stream:
        settings["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    path = OUT / "crypt_residual.json"
    path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atrophy-focus", action="store_true")
    args = parser.parse_args()
    DATA, CACHE, OUT = args.data, args.cache, args.out
    ATROPHY_FOCUS = args.atrophy_focus
    OUT.mkdir(exist_ok=True, parents=True)
    train()
    write_manifest()
