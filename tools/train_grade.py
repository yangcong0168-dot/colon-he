"""Freeze a relative epithelial-injury model using disjoint specimen groups.

Only --stage test opens the reserved reference CSV. Published mouse-level
reference scores are repeated on sections with equal total weight per mouse.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he import severity, transfer
from colon_he.statistics import ordinal_summary

ROOT = Path(__file__).resolve().parents[1]
ASSIGNED = {
    "train": "001 002 003 005 009 011 012 014 016 019 074 081",
    "val": "013 021 022 077",
    "test": "010 017 075 079 083",
}
CANDIDATES = [
    ("mean", "texture", 0.0),
    ("ridge", "texture", 1.0),
    ("ridge", "texture", 10.0),
    ("rbf", "texture", 1.0),
    ("ridge", "transfer", 10.0),
]


def read_csv(path):
    """Read UTF-8 manifest or reference rows as named fields."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    """Save the ordered fields of the per-section measurement rows."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_rows(manifest, partition, require_complete=True):
    """Validate the nonduplicate section records in a single partition."""
    rows = [
        r
        for r in read_csv(manifest)
        if r["split"] == partition and not r.get("duplicate_of", "")
    ]
    allowed = set(ASSIGNED[partition].split())
    actual = {r["mouse_id"].rsplit("-", 1)[-1] for r in rows}
    if not actual.issubset(allowed) or (
        require_complete and actual != allowed
    ):
        raise ValueError(
            (
                f"{partition} inventory does not match the locked mice: "
                f"{actual ^ allowed}."
            )
        )
    hashes = [
        r["decoded_rgb_sha256"] for r in rows if r.get("decoded_rgb_sha256")
    ]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate decoded image in inventory.")
    return rows


def features(rows, base, cache, extractor, encoder_pool):
    """Prepare features without labels; content hash/feature version
    identify cache.
    """
    version = (
        severity.FEATURE_VERSION
        if extractor == "texture"
        else transfer.FEATURE_VERSION
    )
    cache = cache / version
    cache.mkdir(exist_ok=True, parents=True)
    vectors = []
    for row in rows:
        file = base / row["image"]
        with file.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if row.get("image_sha256") and row["image_sha256"] != digest:
            raise ValueError(f"{file.name} checksum mismatch.")
        target = cache / f"{digest}.npy"
        if target.exists():
            values = np.load(target, allow_pickle=False)
        else:
            with Image.open(file) as im:
                rgb = np.asarray(im.convert("RGB"))
            mx, my = (
                float(row.get("mpp_x") or 0.5),
                float(row.get("mpp_y") or 0.5),
            )
            if extractor == "texture":
                values, _ = severity.texture_features(rgb, mx, my)
            else:
                if "encoder" not in encoder_pool:
                    encoder_pool["encoder"] = transfer.load_encoder()
                values, _ = transfer.embedding(
                    rgb, encoder_pool["encoder"], mx, my
                )
            with tempfile.TemporaryDirectory(dir=cache) as stage:
                part = Path(stage) / "vector.npy"
                np.save(part, values)
                part.replace(target)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{file.name} produced non-finite features.")
        vectors.append(values)
    return np.stack(vectors)


def targets(rows, label_path):
    """Match each section to the single reference score for its mouse."""
    label_rows = read_csv(label_path)
    lut = {r["mouse_id"]: float(r["epithelial_change_z"]) for r in label_rows}
    if len(lut) != len(label_rows):
        raise ValueError("Multiple reference records for a mouse.")
    return np.array([lut[r["mouse_id"]] for r in rows])


def weights(ids):
    """Assign sections inverse counts so each mouse has equal total weight."""
    counts = Counter(ids)
    return np.array([1.0 / counts[i] for i in ids])


def fit_model(x, y, ids, kind, penalty, source):
    """Use a dual ridge solve for high-dimensional transfer features and
    few mice.
    """
    w = weights(ids)
    mu = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w))
    scale[scale < 1e-7] = 1.0
    z = np.clip((x - mu) / scale, -6, 6)
    intercept = float(np.average(y, weights=w))
    centered = y - intercept
    result = {
        "kind": kind,
        "penalty": penalty,
        "center": mu.tolist(),
        "scale": scale.tolist(),
        "intercept": intercept,
        "feature_source": source,
        "feature_version": severity.FEATURE_VERSION
        if source == "texture"
        else transfer.FEATURE_VERSION,
        "feature_names": list(severity.FEATURE_NAMES)
        if source == "texture"
        else [f"imagenet_{i}" for i in range(x.shape[1])],
    }
    if kind == "mean":
        return result
    if kind == "rbf":
        gamma = 1.0 / z.shape[1]
        kernel = np.exp(
            -np.sum((z[:, None, :] - z[None, :, :]) ** 2, axis=2) * gamma
        )
        result.update(gamma=gamma, anchors=z.tolist())
    else:
        kernel = z @ z.T
    alpha = np.linalg.solve(kernel + np.diag(penalty / w), centered)
    result["coef"] = (z.T @ alpha if kind == "ridge" else alpha).tolist()
    return result


def assess(rows, y, z):
    """Evaluate section estimates and group results by source mouse."""
    groups = np.array([r["mouse_id"] for r in rows])
    mice = []
    for mouse in sorted(set(groups)):
        mask = groups == mouse
        if len(set(y[mask])) != 1:
            raise ValueError("Mouse has conflicting target values.")
        mice.append(
            dict(
                mouse_id=mouse,
                n_images=int(mask.sum()),
                reference_z=float(y[mask][0]),
                prediction_mean_z=float(z[mask].mean()),
                section_mae_z=float(np.abs(z[mask] - y[mask]).mean()),
                section_band_accuracy=float(
                    np.mean(
                        [
                            severity.band(i) == severity.band(y[mask][0])
                            for i in z[mask]
                        ]
                    )
                ),
            )
        )
    metrics = ordinal_summary(
        [r["reference_z"] for r in mice],
        [r["prediction_mean_z"] for r in mice],
    )
    metrics["single_section_mouse_macro_mae_z"] = float(
        np.mean([r["section_mae_z"] for r in mice])
    )
    metrics["single_section_mouse_macro_band_accuracy"] = float(
        np.mean([r["section_band_accuracy"] for r in mice])
    )
    metrics["n_images"] = len(rows)
    return metrics, mice


def _stored(path, obj):
    """Save finite model parameters or performance metrics as UTF-8 JSON."""
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8"
    )


def execute(stage, manifest, cache, model_dir, out):
    """Run feature preparation, model selection, or held-out grade
    evaluation.
    """
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    out.mkdir(exist_ok=True, parents=True)
    model_dir.mkdir(exist_ok=True, parents=True)
    net = {}
    base = manifest.parent
    if stage in ("prepare", "fit"):
        partitions = ("train", "val")
        data = {
            p: load_rows(manifest, p, require_complete=stage != "prepare")
            for p in partitions
        }
        x = {}
        for source in ("texture", "transfer"):
            for p in partitions:
                print(
                    f"Extracting {source}: {p}, {len(data[p])} sections",
                    flush=True,
                )
                x[p, source] = features(data[p], base, cache, source, net)
        if stage == "prepare":
            return
        if (model_dir / "injury.json").exists():
            raise ValueError(
                "A frozen grade model exists; select a new model directory."
            )
        y = {
            p: targets(data[p], base / f"figure9_labels_{p}.csv")
            for p in partitions
        }
        ids = {p: [r["mouse_id"] for r in data[p]] for p in partitions}
        evaluated = []
        for kind, source, a in CANDIDATES:
            model = fit_model(
                x["train", source], y["train"], ids["train"], kind, a, source
            )
            pred = severity.predict_scores(x["val", source], model)
            metric, mice = assess(data["val"], y["val"], pred)
            evaluated.append(
                dict(
                    kind=kind,
                    source=source,
                    penalty=a,
                    metrics=metric,
                    per_mouse=mice,
                )
            )
        winner = min(
            evaluated,
            key=lambda r: r["metrics"]["single_section_mouse_macro_mae_z"],
        )
        source = winner["source"]
        final = fit_model(
            np.vstack([x[p, source] for p in partitions]),
            np.concatenate([y[p] for p in partitions]),
            ids["train"] + ids["val"],
            winner["kind"],
            winner["penalty"],
            source,
        )
        final.update(
            deployment_status="uninformative_baseline"
            if final["kind"] == "mean"
            else "exploratory_internal",
            reference_doi="10.1371/journal.pone.0252429.g009",
            reference_unit="mouse",
            development_mice=sorted(set(ids["train"] + ids["val"])),
            selection_mae_z=winner["metrics"][
                "single_section_mouse_macro_mae_z"
            ],
        )
        _stored(model_dir / "injury.json", final)
        baseline = fit_model(
            x["train", "texture"],
            y["train"],
            ids["train"],
            "mean",
            0,
            "texture",
        )
        baseline["intercept"] = final["intercept"]
        _stored(model_dir / "grade_baseline.json", baseline)
        _stored(
            out / "grade_selection.json",
            {
                "candidates": evaluated,
                "selected": {
                    k: winner[k] for k in ("kind", "source", "penalty")
                },
                "endpoint": "Figure 9b mouse epithelial change z; digitized",
            },
        )
        print(
            "Selected",
            winner["kind"],
            source,
            winner["metrics"]["single_section_mouse_macro_mae_z"],
        )
        return
    if not (model_dir / "analysis_freeze.json").is_file():
        raise ValueError("Freeze all model/selection settings before testing.")
    if (out / "grade_test.json").exists():
        raise ValueError("Test report already exists.")
    model = json.loads((model_dir / "injury.json").read_text())
    rows = load_rows(manifest, "test")
    x = features(rows, base, cache, model["feature_source"], net)
    y = targets(rows, base / "figure9_labels_test.csv")
    z = severity.predict_scores(x, model)
    metrics, mice = assess(rows, y, z)
    baseline, _ = assess(rows, y, np.repeat(model["intercept"], len(y)))
    write_csv(out / "grade_test_mice.csv", mice)
    write_csv(
        out / "grade_test_sections.csv",
        [
            dict(
                sample_id=r["sample_id"],
                mouse_id=r["mouse_id"],
                mouse_reference_z=float(a),
                single_section_estimate_z=float(b),
            )
            for r, a, b in zip(rows, y, z)
        ],
    )
    _stored(
        out / "grade_test.json",
        {"selected": metrics, "development_mean_baseline": baseline},
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "fit", "test"))
    p.add_argument("manifest", type=Path)
    p.add_argument("--cache", type=Path, default=ROOT / ".cache/severity")
    p.add_argument("--weights", type=Path, default=ROOT / "weights")
    p.add_argument("--out", type=Path, default=ROOT / "reports")
    a = p.parse_args()
    execute(a.stage, a.manifest, a.cache, a.weights, a.out)
