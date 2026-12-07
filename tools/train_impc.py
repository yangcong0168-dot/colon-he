"""Fit and evaluate the IMPC 0–3 epithelial-injury predictor on disjoint
mice.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he import impc, impc_finetune, transfer
from train_grade import fit_model, weights as mouse_weights
from study_sources import matches_study_file

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("train", "val", "test")
CANDIDATES = [
    ("mean", "texture", 0.0),
    *[
        (kind, features, penalty)
        for kind in ["ridge"]
        for features in ("texture", "global", "multiscale")
        for penalty in (10.0, 100.0)
    ],
    ("ordinal_neural", "multiscale", 0.001),
]


def split_of(mouse):
    """Assign a mouse to a stable partition using its hashed identifier."""
    value = (
        int(
            hashlib.sha256(("colon-he-impc-v1:" + mouse).encode()).hexdigest()[
                :8
            ],
            16,
        )
        % 10
    )
    return "test" if value < 2 else ("val" if value < 4 else "train")


def checksum(path):
    """Hash an artifact, normalizing line endings in Python and Markdown."""
    if path.suffix in {".py", ".md"}:
        return hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(file, value):
    """Write a new finite JSON study record without replacing prior results."""
    with file.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


class Features:
    """Persist fixed score-blind features by image checksum for restartable
    training.
    """

    def __init__(self, cache):
        """Create the versioned feature cache and defer loading the image
        encoder.
        """
        self.cache = cache / impc.FEATURE_VERSION
        self.cache.mkdir(exist_ok=True, parents=True)
        self.encoder = None

    def for_path(self, path):
        """Load or compute finite image features keyed by the source digest."""
        digest = checksum(path)
        target = self.cache / (digest + ".npz")
        if not target.is_file():
            if self.encoder is None:
                self.encoder = transfer.load_encoder()
            blocks = impc.feature_blocks(impc.imread(path), self.encoder)
            with tempfile.TemporaryDirectory(dir=self.cache) as temp:
                stage = Path(temp) / "vec.npz"
                np.savez_compressed(
                    stage,
                    hand=blocks[0],
                    global_view=blocks[1],
                    local=blocks[2],
                )
                stage.replace(target)
        with np.load(target, allow_pickle=False) as f:
            blocks = (f["hand"], f["global_view"], f["local"])
        if any(not np.isfinite(block).all() for block in blocks):
            raise ValueError("Non-finite image features: " + str(path))
        return digest, blocks


def manifest_path(folder, part):
    """Locate the development or sealed test labels for a partition."""
    return (
        folder / "sealed/test_labels.csv"
        if part == "test"
        else folder / f"{part}_labels.csv"
    )


def read_rows(folder, part):
    """Verify source records and the two eligible photos for each mouse."""
    path = manifest_path(folder, part)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [
            {
                **r,
                "mouse_id": r["specimen_id"],
                "sample_id": r["observation_id"],
                "epithelium_1": r["section1_epithelium"],
                "epithelium_2": r["section2_epithelium"],
            }
            for r in csv.DictReader(f)
        ]
    if not rows or any(split_of(r["mouse_id"]) != part for r in rows):
        raise ValueError(f"Invalid or empty locked mouse partition {part}.")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate IMPC sample identifiers.")
    eligible_path = folder / "eligible_mice.csv"
    with eligible_path.open(encoding="utf-8-sig", newline="") as stream:
        eligible = {r["specimen_id"] for r in csv.DictReader(stream)}
    rows = [r for r in rows if r["mouse_id"] in eligible]
    with (folder / f"files_{part}.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        media = {r["observation_id"]: r for r in csv.DictReader(stream)}
    for row in rows:
        record = media[row["sample_id"]]
        if (
            (record["width"], record["height"]) != ("3664", "2748")
            or record["error"]
            or not record["sha256"]
        ):
            raise ValueError("Media audit and acquisition manifest disagree.")
        row["image_sha256"] = record["sha256"]
    if not rows or len(rows) != 2 * len({r["mouse_id"] for r in rows}):
        raise ValueError(
            "Requires two eligible photos for each included mouse."
        )
    return rows


def load(folder, part, features, endpoint):
    """Align validated image features and scores for the requested endpoint."""
    rows = read_rows(folder, part)
    blocks = []
    mice = []
    y = []
    same = []
    hashes = []
    for i, row in enumerate(rows):
        refs = [float(row[k]) for k in ("epithelium_1", "epithelium_2")]
        if not all(np.isfinite(v) and 0 <= v <= 3 for v in refs):
            raise ValueError(
                "Original epithelium components are out of range."
            )
        digest, vector = features.for_path(folder / row["image"])
        if row.get("image_sha256") and digest != row["image_sha256"]:
            raise ValueError(
                "Image checksum differs from acquisition manifest."
            )
        blocks.append(vector)
        mice.append(row["mouse_id"])
        hashes.append(digest)
        y.append(
            refs[int(row["section"]) - 1]
            if endpoint == "section"
            else np.mean(refs)
        )
        same.append(refs[0] == refs[1] and float(refs[0]).is_integer())
        if i % 50 == 49:
            print(f"{part}: {i + 1}/{len(rows)}", flush=True)
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate image content within a partition.")
    return dict(
        rows=rows,
        ids=np.array(mice),
        y=np.array(y),
        same=np.array(same),
        hashes=hashes,
        x={
            name: np.stack([impc.combine(b, name) for b in blocks])
            for name in ("texture", "global", "multiscale")
        },
    )


def half_up(x):
    """Clip predictions to the original scale and round ties upward."""
    return np.floor(np.clip(x, 0, 3) + 0.5).astype(int)


def ring_views(folder, rows):
    """Prepare the per-section RGB views for the fine-tuning candidate."""
    return np.stack(
        [
            impc_finetune.ring_view(impc.imread(folder / r["image"]))
            for r in rows
        ]
    )


def fit_candidate(x, y, ids, kind, penalty):
    """Fit the chosen predictor on the supplied development observations."""
    if kind != "ordinal_neural":
        return fit_model(x, y, ids, kind, penalty, "impc")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(20261207)
    w = mouse_weights(ids)
    mu = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w))
    scale[scale < 1e-7] = 1.0
    z = np.clip((x - mu) / scale, -6, 6).astype(np.float32)
    soft = np.clip(y[:, None] - np.arange(3), 0, 1).astype(np.float32)
    w = (w / w.mean()).astype(np.float32)
    inp = tf.keras.Input((x.shape[1],))
    hidden = tf.keras.layers.Dense(
        32,
        activation="tanh",
        kernel_regularizer=tf.keras.regularizers.L2(penalty),
    )
    axis = tf.keras.layers.Dense(1)
    latent = axis(tf.keras.layers.Dropout(0.25)(hidden(inp)))
    cutoffs = tf.constant([[-1.0, 0.0, 1.0]], tf.float32)
    pred = tf.keras.layers.Lambda(lambda v: tf.math.sigmoid(v - cutoffs))(
        latent
    )
    net = tf.keras.Model(inp, pred)
    net.compile(
        optimizer=tf.keras.optimizers.Adam(0.0005), loss="binary_crossentropy"
    )
    rng = np.random.default_rng(20261207)
    for _ in range(35):
        order = rng.permutation(len(z))
        for start in range(0, len(z), 48):
            i = order[start : start + 48]
            net.train_on_batch(z[i], soft[i], sample_weight=w[i])
    hw, hb = hidden.get_weights()
    aw, ab = axis.get_weights()
    return {
        "kind": kind,
        "penalty": penalty,
        "center": mu.tolist(),
        "scale": scale.tolist(),
        "hidden": hw.tolist(),
        "hidden_bias": hb.tolist(),
        "axis": aw.tolist(),
        "axis_bias": ab.tolist(),
        "intercept": float(np.average(y, weights=w)),
    }


def evaluate(ids, reference, estimate, bootstrap=False):
    """Summarize continuous and rounded errors with optional mouse
    bootstrap.
    """
    reference = np.asarray(reference)
    estimate = np.clip(estimate, 0, 3)
    refband, predband = half_up(reference), half_up(estimate)
    unique = np.unique(ids)
    confusion = np.zeros((4, 4))
    count_table = np.zeros((4, 4), int)
    mouse_mae = []
    mouse_rmse2 = []
    mouse_accuracy = []
    mouse_errors2 = []
    paired = []
    for mouse in unique:
        keep = ids == mouse
        a, b = refband[keep], predband[keep]
        error = reference[keep] - estimate[keep]
        mouse_mae.append(float(np.abs(error).mean()))
        mouse_rmse2.append(float(np.mean(error**2)))
        mouse_accuracy.append(float(np.mean(a == b)))
        mouse_errors2.append(float(np.mean(np.abs(a - b) >= 2)))
        paired.append(
            [float(reference[keep].mean()), float(estimate[keep].mean())]
        )
        table = np.zeros((4, 4), int)
        np.add.at(table, (a, b), 1)
        count_table += table
        confusion += table / keep.sum()
    expected = np.outer(confusion.sum(0), confusion.sum(1)).T / len(unique)
    distance = (np.arange(4)[:, None] - np.arange(4)[None, :]) ** 2
    denominator = (expected * distance).sum()
    counts = confusion.sum(axis=1)
    pairs = np.asarray(paired)
    res = {
        "n_mice": len(unique),
        "n_sections": len(ids),
        "single_section_mouse_macro_mae": float(np.mean(mouse_mae)),
        "single_section_mouse_macro_rmse": float(
            np.sqrt(np.mean(mouse_rmse2))
        ),
        "exact_rounded_grade_accuracy_mouse_macro": float(
            np.mean(mouse_accuracy)
        ),
        "distant_errors_mouse_macro": float(np.mean(mouse_errors2)),
        "quadratic_weighted_kappa": float(
            1 - (confusion * distance).sum() / denominator
        )
        if denominator
        else None,
        "per_grade_recall": [
            float(confusion[i, i] / v) if v else None
            for i, v in enumerate(counts)
        ],
        "confusion_image_counts_true_rows": count_table.tolist(),
        "confusion_mouse_weights_true_rows": confusion.tolist(),
        "mouse_pooled_prediction_mae": float(
            np.abs(pairs[:, 0] - pairs[:, 1]).mean()
        ),
    }
    res["mouse_pooled_spearman"] = (
        float(spearmanr(pairs[:, 0], pairs[:, 1]).statistic)
        if np.ptp(pairs[:, 0]) > 0 and np.ptp(pairs[:, 1]) > 0
        else None
    )
    if bootstrap:
        res["by_reference_grade"] = {}
        for level in range(4):
            take = refband == level
            if not take.any():
                continue
            within = mouse_weights(ids[take])
            err = estimate[take] - reference[take]
            res["by_reference_grade"][str(level)] = {
                "n_sections": int(take.sum()),
                "n_mice": len(set(ids[take])),
                "mean_signed_error": float(np.average(err, weights=within)),
                "mean_absolute_error": float(
                    np.average(np.abs(err), weights=within)
                ),
            }
        indices = np.random.default_rng(20261207).integers(
            0, len(unique), size=(5000, len(unique))
        )
        res["bootstrap_95pct_mouse_cluster"] = {
            key: np.percentile(
                np.asarray(data)[indices].mean(axis=1), [2.5, 97.5]
            ).tolist()
            for key, data in [
                ("single_section_mouse_macro_mae", mouse_mae),
                ("exact_rounded_grade_accuracy_mouse_macro", mouse_accuracy),
            ]
        }
    return res


def fit(args, features):
    """Select a model on validation mice and freeze the final estimator."""
    if (args.weights / "impc_injury.json").exists() or (
        args.weights / "impc_freeze.json"
    ).exists():
        raise ValueError(
            (
                "Already frozen. Use a separate empty weights directory for "
                "reproduction."
            )
        )
    dev = {
        part: load(args.data, part, features, args.endpoint)
        for part in ("train", "val")
    }
    train, val = dev["train"], dev["val"]
    if set(train["hashes"]) & set(val["hashes"]):
        raise ValueError("Duplicate content across development partitions.")
    results = []
    for kind, feature_set, penalty in CANDIDATES:
        model = fit_candidate(
            train["x"][feature_set], train["y"], train["ids"], kind, penalty
        )
        pred = impc.model_scores(val["x"][feature_set], model)
        metric = evaluate(val["ids"], val["y"], pred)
        results.append(
            dict(
                kind=kind,
                feature_set=feature_set,
                penalty=penalty,
                metrics=metric,
            )
        )
    stop_time = (
        datetime.fromisoformat(args.candidate_deadline_utc)
        if args.candidate_deadline_utc
        else None
    )
    views = [ring_views(args.data, s["rows"]) for s in (train, val)]
    omitted = []
    try:
        tuned = impc_finetune.fit(
            views[0], train["y"], train["ids"], stop_time
        )
        estimated = impc_finetune.estimate(tuned, views[1])
        results.append(
            dict(
                kind="fine_tuned_ring",
                feature_set="whole_ring",
                penalty=0.0,
                metrics=evaluate(val["ids"], val["y"], estimated),
            )
        )
        del tuned
    except TimeoutError as error:
        omitted.append(str(error))

    def validation_mae(candidate):
        """Return the mouse-weighted validation error used for selection."""
        return candidate["metrics"]["single_section_mouse_macro_mae"]

    winner = min(results, key=validation_mae)
    if winner["kind"] == "fine_tuned_ring":
        try:
            all_ids = np.r_[train["ids"], val["ids"]]
            all_y = np.r_[train["y"], val["y"]]
            net = impc_finetune.fit(
                np.vstack(views), all_y, all_ids, stop_time
            )
            filename = "impc_whole_ring_delta.npz"
            final = {
                "kind": "fine_tuned_ring",
                "intercept": float(
                    np.average(all_y, weights=mouse_weights(all_ids))
                ),
                "delta_file": filename,
                "delta_sha256": impc_finetune.save_delta(
                    net, args.weights / filename
                ),
            }
        except TimeoutError as error:
            omitted.append(str(error) + " (final refit)")
            winner = min(
                (r for r in results if r["kind"] != "fine_tuned_ring"),
                key=validation_mae,
            )
    selected = winner["feature_set"]
    if winner["kind"] != "fine_tuned_ring":
        final = fit_candidate(
            np.vstack([s["x"][selected] for s in (train, val)]),
            np.r_[train["y"], val["y"]],
            np.r_[train["ids"], val["ids"]],
            winner["kind"],
            winner["penalty"],
        )
    final.pop("feature_names", None)
    final["feature_version"] = impc.FEATURE_VERSION
    final["reference_endpoint"] = (
        "同鼠同张切片的上皮评分"
        if args.endpoint == "section"
        else "同鼠两个结肠部位上皮评分的平均值"
    )
    final["reference_unit"] = args.endpoint
    final["feature_set"] = selected
    vmae = winner["metrics"]["single_section_mouse_macro_mae"]
    base = results[0]["metrics"]["single_section_mouse_macro_mae"]
    final["release_eligible"] = bool(
        winner["kind"] != "mean" and vmae <= 0.95 * base
    )
    final["status"] = (
        "exploratory_original_scale"
        if final["release_eligible"]
        else "insufficient_validation_gain"
    )
    final["mean_baseline"] = final["intercept"]
    ids = np.r_[train["ids"], val["ids"]]
    all_y = np.r_[train["y"], val["y"]]
    final["median_baseline"] = float(
        np.median([all_y[ids == mouse].mean() for mouse in np.unique(ids)])
    )
    final["modal_grade_baseline"] = int(
        np.argmax(
            np.bincount(
                half_up(all_y), weights=mouse_weights(ids), minlength=4
            )
        )
    )
    save_json(
        args.reports / "impc_selection.json",
        dict(
            candidates=results,
            incomplete_candidates=omitted,
            selected={
                k: winner[k] for k in ("kind", "feature_set", "penalty")
            },
            endpoint=args.endpoint,
            train_mice=len(set(train["ids"])),
            val_mice=len(set(val["ids"])),
            train_sections=len(train["rows"]),
            val_sections=len(val["rows"]),
        ),
    )
    save_json(args.weights / "impc_injury.json", final)
    meta = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": args.endpoint,
        "model_sha256": checksum(args.weights / "impc_injury.json"),
        "features_sha256": checksum(ROOT / "colon_he/impc.py"),
        "ring_candidate_sha256": checksum(ROOT / "colon_he/impc_finetune.py"),
        "training_code_sha256": checksum(Path(__file__)),
        "eligible_mice_sha256": checksum(args.data / "eligible_mice.csv"),
        "development_genes": sorted(
            {
                r["gene_symbol"]
                for s in (train, val)
                for r in s["rows"]
                if r["gene_symbol"]
            }
        ),
        "development_litters": sorted(
            {
                r["litter_id"]
                for s in (train, val)
                for r in s["rows"]
                if r["litter_id"]
            }
        ),
        "development_image_hashes": sorted(
            set(train["hashes"] + val["hashes"])
        ),
        "development_manifests": {
            p: checksum(manifest_path(args.data, p)) for p in ("train", "val")
        },
    }
    save_json(args.weights / "impc_freeze.json", meta)
    print(
        "IMPC selected",
        winner["kind"],
        selected,
        "validation",
        vmae,
        "baseline",
        base,
        flush=True,
    )


def test(args, features):
    """Verify the freeze before evaluating the reserved mouse cohort."""
    freeze = json.loads(
        (args.weights / "impc_freeze.json").read_text(encoding="utf-8")
    )
    path = args.weights / "impc_injury.json"
    if (args.reports / "impc_test.json").exists() or checksum(path) != freeze[
        "model_sha256"
    ]:
        raise ValueError("Already assessed or changed model.")
    sources = {
        ROOT / "colon_he/impc.py": "features_sha256",
        ROOT / "colon_he/impc_finetune.py": "ring_candidate_sha256",
        Path(__file__): "training_code_sha256",
    }
    for source, key in sources.items():
        if not matches_study_file(source, freeze[key], checksum(source)):
            raise ValueError(f"Source changed after study freeze: {source}")
    model = json.loads(path.read_text(encoding="utf-8"))
    if (
        checksum(args.data / "eligible_mice.csv")
        != freeze["eligible_mice_sha256"]
    ):
        raise ValueError("Media eligibility changed after fitting.")
    held = load(args.data, "test", features, freeze["endpoint"])
    if set(held["hashes"]) & set(freeze["development_image_hashes"]):
        raise ValueError("Development/test duplicate content.")
    ids, y = held["ids"], held["y"]
    if model["kind"] == "fine_tuned_ring":
        net = impc_finetune.load_delta(
            args.weights / model["delta_file"], model["delta_sha256"]
        )
        pred = impc_finetune.estimate(net, ring_views(args.data, held["rows"]))
    else:
        pred = np.clip(
            impc.model_scores(held["x"][model["feature_set"]], model), 0, 3
        )
    reports = {"selected": evaluate(ids, y, pred, True)}
    for key in ("mean_baseline", "median_baseline", "modal_grade_baseline"):
        reports[key] = evaluate(ids, y, np.full_like(y, model[key]))
    same = held["same"]
    if same.any():
        reports["concordant_integer_reference_subset"] = evaluate(
            ids[same], y[same], pred[same], True
        )
    known_genes = set(freeze["development_genes"])
    unseen = np.array(
        [
            bool(r["gene_symbol"] and r["gene_symbol"] not in known_genes)
            for r in held["rows"]
        ]
    )
    if unseen.any():
        reports["previously_unseen_gene_symbols"] = evaluate(
            ids[unseen], y[unseen], pred[unseen], True
        )
    dev_litters = set(freeze["development_litters"])
    litters = {r["litter_id"] for r in held["rows"] if r["litter_id"]}
    reports["metadata_overlap"] = {
        "heldout_distinct_litters_with_id": len(litters),
        "litter_ids_also_in_development": len(litters & dev_litters),
        "unseen_gene_mice": len(set(ids[unseen])),
    }
    details = [
        {
            "sample_id": r["sample_id"],
            "mouse_id": r["mouse_id"],
            "reference": float(a),
            "prediction": float(b),
            "concordant_integer": bool(c),
        }
        for r, a, b, c in zip(held["rows"], y, pred, same)
    ]
    with (args.reports / "impc_test_sections.csv").open(
        "x", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=details[0])
        writer.writeheader()
        writer.writerows(details)
    save_json(args.reports / "impc_test.json", reports)
    print("IMPC final", json.dumps(reports["selected"], indent=2), flush=True)


def main():
    """Prepare features, fit the selected model, or score the test cohort."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit", "test"))
    p.add_argument("data", type=Path)
    p.add_argument("--weights", type=Path, default=ROOT / "weights")
    p.add_argument("--reports", type=Path, default=ROOT / "reports")
    p.add_argument("--cache", type=Path, default=ROOT / ".cache/impc")
    p.add_argument(
        "--candidate-deadline-utc",
        help="Optional ISO UTC deadline for whole-ring candidate development.",
    )
    p.add_argument(
        "--endpoint", choices=("section", "mouse_average"), default="section"
    )
    p.add_argument(
        "--watch-minutes",
        type=float,
        default=0.0,
        help="During prepare only, cache newly downloaded development images.",
    )
    a = p.parse_args()
    a.weights.mkdir(exist_ok=True, parents=True)
    a.reports.mkdir(exist_ok=True, parents=True)
    features = Features(a.cache)
    if a.stage == "prepare":
        until = time.monotonic() + a.watch_minutes * 60
        seen = set()
        while True:
            for part in ("train", "val"):
                paths = sorted((a.data / "images" / part).glob("*.jpg"))
                for file in paths:
                    if file not in seen:
                        features.for_path(file)
                        seen.add(file)
                        if len(seen) % 100 == 0:
                            print(
                                "Cached",
                                len(seen),
                                "development images",
                                flush=True,
                            )
            if time.monotonic() >= until:
                print("Cached", len(seen), "development images", flush=True)
                break
            time.sleep(5)
    elif a.stage == "fit":
        fit(a, features)
    else:
        test(a, features)


if __name__ == "__main__":
    main()
