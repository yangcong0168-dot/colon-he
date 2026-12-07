"""Fit/select on fixed development mice, or evaluate frozen weights on the
reserved mice.

Run with --help. The fit command never opens an image from the test
split. The local data directory contains one folder per section, each
with crop.png and mucosa_mask.png at the original 0.5 µm/pixel
calibration.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.mucosa import (
    FEATURE_VERSION,
    GRID_MPP,
    grid_mask,
    load_mucosa_model,
    predict_grid_mask,
    section_features,
    vote_map,
)

SPLIT = {
    "train": {"002": ["1", "2", "5"], "005": ["1", "3"], "016": ["1", "8"]},
    "val": {"013": ["10", "13", "a1"], "077": ["1"]},
    "test": {"079": ["1", "5"], "083": ["2"]},
}
DEPTHS = (10, 16)
THRESHOLDS = (0.40, 0.50, 0.60)
SOURCE_MPP = 0.5
SEED = 43197


def samples(root, split):
    """Yield mouse IDs and section directories for the predefined partition."""
    for mouse, sections in SPLIT[split].items():
        for section in sections:
            yield mouse, root / f"DSS-2018-28-{mouse}_{section}"


def load_section(folder):
    """Read image features and check that the mucosa mask is aligned."""
    with Image.open(folder / "crop.png") as im:
        rgb = np.asarray(im.convert("RGB"))
    with Image.open(folder / "mucosa_mask.png") as im:
        target = np.asarray(im.convert("L")) > 127
    if target.shape != rgb.shape[:2] or not target.any() or target.all():
        raise ValueError(
            f"Expected a nontrivial, matching binary mucosa mask in {folder}"
        )
    return section_features(rgb, SOURCE_MPP), target


def training_rows(features, target, max_rows, sample_name):
    """Sample mucosa, stained background, and glass pixels reproducibly."""
    h, w = features.shape[:2]
    label = cv2.resize(
        target.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    ).ravel()
    rows = features.reshape(-1, features.shape[-1])
    pos = np.flatnonzero(label)
    neg = np.flatnonzero(label == 0)
    # Oversample hard background such as muscle/submucosa; keep glass
    # represented.
    stained = rows[:, :3].mean(axis=1) > 0.075
    hard = neg[stained[neg]]
    easy = neg[~stained[neg]]
    seed = SEED + int.from_bytes(
        hashlib.sha256(sample_name.encode()).digest()[:4], "little"
    )
    rng = np.random.default_rng(seed)
    picks = [
        rng.choice(ids, min(len(ids), n), replace=False)
        for ids, n in (
            (pos, round(max_rows * 0.42)),
            (hard, round(max_rows * 0.45)),
            (easy, round(max_rows * 0.13)),
        )
    ]
    index = np.concatenate(picks)
    rng.shuffle(index)
    return rows[index], label[index].astype(np.int32)


def fit_forest(rows, depth):
    """Train an OpenCV pixel classifier with the requested tree depth."""
    cv2.setRNGSeed(SEED)
    model = cv2.ml.RTrees_create()
    model.setMaxDepth(depth)
    model.setMinSampleCount(18)
    model.setActiveVarCount(8)
    model.setCalculateVarImportance(False)
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 64, 0.0))
    predictors = np.concatenate([r[0] for r in rows])
    labels = np.concatenate([r[1] for r in rows])
    if not model.train(predictors, cv2.ml.ROW_SAMPLE, labels):
        raise RuntimeError("OpenCV failed to fit the mucosa forest.")
    return model


def compare(mask, ref, mouse, sample, split):
    """Register the predicted grid to the reference and compute mask
    metrics.
    """
    prediction = cv2.resize(
        mask.astype(np.uint8),
        (ref.shape[1], ref.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    tp = int(np.count_nonzero(prediction & ref))
    positive = int(np.count_nonzero(prediction))
    labeled = int(np.count_nonzero(ref))
    return dict(
        mouse_id=mouse,
        sample_id=sample,
        split=split,
        tp=tp,
        fp=positive - tp,
        fn=labeled - tp,
        reference_pixels=labeled,
        predicted_pixels=positive,
        dice=2 * tp / (labeled + positive),
        iou=tp / (labeled + positive - tp),
        sensitivity=tp / labeled,
        precision=tp / positive if positive else 0.0,
        area_relative_error=(positive - labeled) / labeled,
    )


def animal_macro(results):
    """Average section Dice within each mouse, then across mice."""
    scores = {}
    for row in results:
        scores.setdefault(row["mouse_id"], []).append(row["dice"])
    return float(np.mean([np.mean(x) for x in scores.values()]))


def write_rows(path, rows):
    """Save the metrics and specimen identifiers in CSV column order."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(args):
    """Select forest depth and vote threshold on the development mice."""
    rows = []
    for mouse, folder in samples(args.data, "train"):
        print(f"Reading training reference {folder.name}", flush=True)
        feat, target = load_section(folder)
        rows.append(
            training_rows(
                feat, target, 36000 // len(SPLIT["train"][mouse]), folder.name
            )
        )
        del feat, target
    candidates = {}
    for depth in DEPTHS:
        print(f"Fitting development forest, depth {depth}", flush=True)
        candidates[depth] = fit_forest(rows, depth)
    scores = {(d, t): [] for d in DEPTHS for t in THRESHOLDS}
    for mouse, folder in samples(args.data, "val"):
        print(f"Evaluating development section {folder.name}", flush=True)
        feat, target = load_section(folder)
        for depth, forest in candidates.items():
            probabilities = vote_map(feat, forest)
            for t in THRESHOLDS:
                mask = grid_mask(probabilities, t)
                scores[depth, t].append(
                    compare(mask, target, mouse, folder.name, "val")
                )
        rows.append(
            training_rows(
                feat, target, 36000 // len(SPLIT["val"][mouse]), folder.name
            )
        )
        del feat, target
    summary = [
        dict(depth=d, threshold=t, mouse_macro_dice=animal_macro(scores[d, t]))
        for d in DEPTHS
        for t in THRESHOLDS
    ]
    best = max(
        summary,
        key=lambda r: (
            r["mouse_macro_dice"],
            -r["depth"],
            -abs(r["threshold"] - 0.5),
            -r["threshold"],
        ),
    )
    args.reports.mkdir(parents=True, exist_ok=True)
    write_rows(args.reports / "mucosa_validation_candidates.csv", summary)
    write_rows(
        args.reports / "mucosa_validation_sections.csv",
        scores[best["depth"], best["threshold"]],
    )
    print(
        f"Refitting on development mice with fixed choice {best}", flush=True
    )
    final = fit_forest(rows, best["depth"])
    args.weights.mkdir(parents=True, exist_ok=True)
    model_path = args.weights / "mucosa_rtrees.xml.gz"
    final.save(str(model_path))
    spec = dict(
        feature_version=FEATURE_VERSION,
        grid_mpp=GRID_MPP,
        forest=model_path.name,
        vote_threshold=best["threshold"],
        max_depth=best["depth"],
        trees=64,
        seed=SEED,
        validation_mouse_macro_dice=best["mouse_macro_dice"],
        refit_mice=sorted(set(SPLIT["train"]) | set(SPLIT["val"])),
        source=(
            "Shan et al. (2021), https://doi.org/10.1371/journal.pone.0252429"
        ),
        forest_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
    )
    (args.weights / "mucosa_model.json").write_text(
        json.dumps(spec, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(spec, indent=2), flush=True)


def evaluate(args):
    """Score the frozen mucosa classifier on the reserved sections."""
    model = load_mucosa_model(args.weights / "mucosa_model.json")
    measurements = []
    for mouse, folder in samples(args.data, "test"):
        feat, target = load_section(folder)
        mask = predict_grid_mask(feat, model)
        measurements.append(compare(mask, target, mouse, folder.name, "test"))
        print(measurements[-1], flush=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    write_rows(args.reports / "mucosa_test_sections.csv", measurements)
    print(f"Held-out mouse-macro Dice {animal_macro(measurements):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fit", "evaluate"])
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Folder of original manual sections",
    )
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
    cv2.setNumThreads(max(args.threads, 1))
    (fit if args.command == "fit" else evaluate)(args)
