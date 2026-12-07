"""Benchmark crypt area against the published mouse-level injury target."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.update(
    {
        "TF_NUM_INTRAOP_THREADS": "2",
        "TF_NUM_INTEROP_THREADS": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
)

import cv2
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.glands import ROOT, TARGET_MPP, WEIGHT_SHA256, load_gland_model
from colon_he.mucosa import load_mucosa_model, predict_mucosa
from colon_he.statistics import ordinal_summary
from crypt_validation import cached_scores, read_array
from fetch_shan import digest
from fetch_shan_cohort import SPLIT, write_csv


def records(path):
    """Read a section manifest, accepting an optional UTF-8 byte-order mark."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def ordered_sections(rows, splits, limit):
    """Yield calibrated sections in balanced rounds across eligible mice."""
    by_mouse = defaultdict(list)
    for row in rows:
        mouse = row["mouse_id"]
        if SPLIT[mouse[-3:]] != row["split"]:
            raise ValueError(f"Unexpected animal assignment: {mouse}")
        if row["split"] in splits:
            if row.get("mpp_x") and (
                float(row["mpp_x"]) != TARGET_MPP
                or float(row["mpp_y"]) != TARGET_MPP
            ):
                raise ValueError(f"Unexpected calibration: {row['sample_id']}")
            by_mouse[mouse].append(row)
    for group in by_mouse.values():
        group.sort(key=lambda row: row["sample_id"])
    # Every available animal gets its first alphabetic section before any gets
    # its second.
    depth = max(map(len, by_mouse.values()), default=0)
    for i in range(min(limit or depth, depth)):
        for mouse in sorted(by_mouse):
            if i < len(by_mouse[mouse]):
                yield by_mouse[mouse][i]


def read_controls(args):
    """Read the gland cutoff and compute the signature of the area pipeline."""
    spec_path = args.weights / "mucosa_model.json"
    gland_path = args.weights / "gland_settings.json"
    settings = json.loads(gland_path.read_text())
    spec = json.loads(spec_path.read_text())
    if settings["color"] != "raw":
        raise ValueError(
            "This benchmark requires the documented raw-image processing."
        )
    code_sha = digest(ROOT / "colon_he" / "mucosa.py") + digest(
        ROOT / "colon_he" / "mucosa_context.py"
    )
    model_sha = (
        spec["network_sha256"]
        if spec.get("backend") == "context_unet"
        else spec["forest_sha256"]
    )
    signature = hashlib.sha256(
        (
            digest(spec_path)
            + model_sha
            + code_sha
            + digest(gland_path)
            + WEIGHT_SHA256
        ).encode()
    ).hexdigest()
    return settings["threshold"], signature


def saved_features(data, rows, args, allow_compute):
    """Reuse verified section areas or compute missing crypt fractions."""
    cutoff, signature = read_controls(args)
    net = None
    mucosa_model = None

    def gland_net():
        """Load the gland network once for uncached sections."""
        nonlocal net
        if net is None:
            net = load_gland_model(args.weights / "gland_unet.hdf5")
        return net

    results = []
    for row in rows:
        src = data / row["image"]
        # Official inventory supplies SHA; calculate directly for the early
        # development inventory.
        sha = row.get("image_sha256") or digest(src)
        key = args.cache / "area-v1" / signature / (sha + ".json")
        if key.exists():
            measurement = json.loads(key.read_text())
        elif not allow_compute:
            raise FileNotFoundError(
                (
                    f"Missing cached measurement for {row['sample_id']}. "
                    "Run prepare first."
                )
            )
        else:
            start = time.monotonic()
            scores = cached_scores(src.parent, args.cache, gland_net)
            rgb = read_array(src, "RGB")
            if mucosa_model is None:
                mucosa_model = load_mucosa_model(
                    args.weights / "mucosa_model.json"
                )
            mucosa = predict_mucosa(rgb, TARGET_MPP, mucosa_model)
            n = int(np.count_nonzero(mucosa))
            glands = int(np.count_nonzero((scores > cutoff) & mucosa))
            measurement = {
                "crypt_pixels": glands,
                "mucosa_pixels": n,
                "crypt_fraction": glands / n if n else None,
                "qc_status": "ok" if n else "no_predicted_mucosa",
                "threshold": cutoff,
                "mpp": TARGET_MPP,
                "segmentation_signature": signature,
                "image_sha256": sha,
            }
            key.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=key.parent) as tmp:
                pending = Path(tmp) / "measure.json"
                pending.write_text(json.dumps(measurement), encoding="utf-8")
                pending.replace(key)
            print(
                (
                    f"{row['split']} {row['sample_id']} measured in "
                    f"{time.monotonic() - start:.1f}s"
                ),
                flush=True,
            )
        result = {
            k: row[k] for k in ("sample_id", "mouse_id", "split")
        } | measurement
        result["zero_predicted_crypt"] = measurement["crypt_pixels"] == 0
        results.append(result)
    return results


def predict_section(row, linear):
    """Apply the fitted area-to-injury line to one measured section."""
    return linear["intercept"] + linear["slope"] * row["crypt_fraction"]


def fit(train_rows, labels):
    """Fit epithelial injury on crypt fraction, weighting mice equally."""
    count = defaultdict(int)
    for row in train_rows:
        count[row["mouse_id"]] += 1
    x = np.array([[1.0, r["crypt_fraction"]] for r in train_rows])
    y = np.array([labels[r["mouse_id"]] for r in train_rows])
    square_root_weight = np.array(
        [1 / np.sqrt(count[r["mouse_id"]]) for r in train_rows]
    )
    coef, _, rank, _ = np.linalg.lstsq(
        x * square_root_weight[:, None], y * square_root_weight, rcond=None
    )
    if rank != 2 or len(count) < 2:
        raise ValueError(
            "At least two mice and nonconstant area measurements are required."
        )
    return {
        "intercept": float(coef[0]),
        "slope": float(coef[1]),
        "training_mouse_median_z": float(
            np.median([labels[m] for m in count])
        ),
        "train_mice": sorted(count),
        "train_sections": len(train_rows),
        "target": "Fig 9b mouse-level epithelial change z",
        "area_unit": "fraction 0 to 1",
    }


def summarize(measures, labels, linear, out, split, prefix):
    """Write section predictions and errors against mouse references."""
    groups = defaultdict(list)
    rows = []
    for r in measures:
        result = dict(r)
        if r["qc_status"] == "ok":
            result.update(
                label_z=labels[r["mouse_id"]],
                predicted_z=predict_section(r, linear),
            )
            groups[r["mouse_id"]].append(result)
        else:
            result.update(label_z=labels[r["mouse_id"]], predicted_z=None)
        rows.append(result)
    mice = []
    for mouse, values in sorted(groups.items()):
        label = labels[mouse]
        fractions = [r["crypt_fraction"] for r in values]
        pred = np.array([r["predicted_z"] for r in values])
        pooled = sum(r["crypt_pixels"] for r in values) / sum(
            r["mucosa_pixels"] for r in values
        )
        mice.append(
            {
                "mouse_id": mouse,
                "split": split,
                "sections": len(values),
                "label_z": label,
                "mean_fraction": float(np.mean(fractions)),
                "pooled_fraction": pooled,
                "predicted_z": float(pred.mean()),
                "abs_error_z": abs(float(pred.mean()) - label),
                "mean_abs_section_error_z": float(np.abs(pred - label).mean()),
            }
        )
    if not mice:
        raise ValueError("All sections failed QC.")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / f"{prefix}_{split}_sections.csv", rows)
    write_csv(out / f"{prefix}_{split}_mice.csv", mice)
    y = [r["label_z"] for r in mice]
    scores = ordinal_summary(y, [r["predicted_z"] for r in mice])
    scores["equal_mouse_mean_single_section_mae_z"] = float(
        np.mean([r["mean_abs_section_error_z"] for r in mice])
    )
    scores["train_median_baseline_mae_z"] = float(
        np.abs(np.asarray(y) - linear["training_mouse_median_z"]).mean()
    )
    fractions = [r["mean_fraction"] for r in mice]
    scores["fraction_vs_injury_spearman"] = (
        float(spearmanr(fractions, y).statistic)
        if len(set(fractions)) > 1 and len(set(y)) > 1
        else None
    )
    scores["excluded_empty_mucosa_sections"] = sum(
        r["qc_status"] != "ok" for r in rows
    )
    scores["sections"] = len(rows)
    return scores


def main():
    """Run one stage of the crypt-area benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "prepare", "fit-val", "test"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument(
        "--manifest",
        help="Optional development-only interim image inventory",
        type=Path,
    )
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    parser.add_argument(
        "--limit-per-mouse",
        type=int,
        help="Alphabetically first N sections per mouse",
    )
    parser.add_argument(
        "--prepare-test",
        action="store_true",
        help="Prepare only reserved mice after the analysis freeze",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    is_test = args.mode == "test" or args.prepare_test
    if args.prepare_test and args.mode != "prepare":
        parser.error("--prepare-test belongs to the prepare command.")
    if args.limit_per_mouse is not None and args.limit_per_mouse < 1:
        parser.error("The optional section limit must be positive.")
    if is_test and not (args.weights / "analysis_freeze.json").is_file():
        raise ValueError(
            "Reserved animals require the recorded analysis freeze."
        )
    inventory = records(args.manifest or args.data / "cohort_manifest.csv")
    if args.mode == "plan":
        selection = [
            {
                k: row[k]
                for k in ("mouse_id", "sample_id", "split", "image_sha256")
            }
            for row in ordered_sections(inventory, ("train", "val", "test"), 1)
        ]
        if len(selection) != len(SPLIT):
            raise ValueError(
                (
                    "Use the complete frozen cohort manifest to create "
                    "the sampling plan."
                )
            )
        args.out.mkdir(parents=True, exist_ok=True)
        write_csv(args.out / "area_first_sampling.csv", selection)
        return
    splits = ("test",) if is_test else ("train", "val")
    order = list(ordered_sections(inventory, splits, args.limit_per_mouse))
    if not order:
        raise ValueError("No eligible, matching section.")
    measured = saved_features(args.data, order, args, args.mode == "prepare")
    if args.mode == "prepare":
        return
    labels = {
        r["mouse_id"]: float(r["epithelial_change_z"])
        for s in splits
        for r in records(args.data / f"figure9_labels_{s}.csv")
    }
    prefix = (
        "area_first"
        if args.limit_per_mouse == 1
        else (
            f"area_first{args.limit_per_mouse}"
            if args.limit_per_mouse
            else "area_all"
        )
    )
    linear_path = args.out / f"{prefix}_linear.json"
    if set(labels) != {r["mouse_id"] for r in measured}:
        raise ValueError(
            "A requested mouse has no measured section in the inventory."
        )
    sig = measured[0]["segmentation_signature"]
    if args.mode == "fit-val":
        linear = fit(
            [
                r
                for r in measured
                if r["split"] == "train" and r["qc_status"] == "ok"
            ],
            labels,
        )
        linear.update(
            segmentation_signature=sig, limit_per_mouse=args.limit_per_mouse
        )
        args.out.mkdir(parents=True, exist_ok=True)
        linear_path.write_text(
            json.dumps(linear, indent=2) + "\n", encoding="utf-8"
        )
    else:
        linear = json.loads(linear_path.read_text())
        if (
            sig != linear["segmentation_signature"]
            or args.limit_per_mouse != linear["limit_per_mouse"]
        ):
            raise ValueError(
                (
                    "Use the same section sampling and frozen "
                    "segmentation as the fitted comparator."
                )
            )
    summary = {
        s: summarize(
            [r for r in measured if r["split"] == s],
            labels,
            linear,
            args.out,
            s,
            prefix,
        )
        for s in splits
    }
    (args.out / f"{prefix}_{args.mode}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
