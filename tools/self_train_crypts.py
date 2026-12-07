"""Matched research-only manual vs teacher-assisted training, using
development animals.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he import crypt_challenger as crypt
from colon_he.glands import WEIGHT_SHA256, load_gland_model
from crypt_validation import cached_scores
from fetch_impc_histology import read_csv, write_csv

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

SEED, PATCH = 20261208, 128
CHECKPOINTS = (160, 320, 480)
GROUPS = ("manual_only", "teacher_assisted")


def digest(path):
    """Hash an input file in blocks for the self-training protocol."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_new(path, data):
    """Create a JSON record and refuse to overwrite an existing result."""
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def lock(a):
    """Fix the manual and unlabeled panels before fitting either model."""
    manual = read_csv(a.data / "manifest.csv")
    cohort = read_csv(a.data / "cohort_manifest.csv")
    known_mice = {r["mouse_id"] for r in manual}
    selected = []
    for role, split in (
        ("manual_train", "train"),
        ("manual_validation", "val"),
    ):
        for r in sorted(
            (r for r in manual if r["split"] == split),
            key=lambda r: r["sample_id"],
        ):
            selected.append(
                {
                    "role": role,
                    "mouse_id": r["mouse_id"],
                    "sample_id": r["sample_id"],
                    "image": r["image"],
                    "sha256": r["image_sha256"],
                }
            )
    extra = defaultdict(list)
    for r in cohort:
        if (
            r["split"] == "train"
            and r["mouse_id"] not in known_mice
            and not r["duplicate_of"]
            and (a.data / r["image"]).is_file()
        ):
            extra[r["mouse_id"]].append(r)
    for m in sorted(extra)[:8]:
        r = min(extra[m], key=lambda r: r["sample_id"])
        selected.append(
            {
                "role": "unlabeled_train",
                "mouse_id": m,
                "sample_id": r["sample_id"],
                "image": r["image"],
                "sha256": r["image_sha256"],
            }
        )
    roles = {
        role: [r for r in selected if r["role"] == role]
        for role in ("manual_train", "manual_validation", "unlabeled_train")
    }
    if [len(roles[r]) for r in roles] != [7, 4, 8]:
        raise ValueError("Source manifest eligibility differs.")
    if {r["mouse_id"].rsplit("-", 1)[1] for r in roles["manual_train"]} != {
        "002",
        "005",
        "016",
    }:
        raise ValueError("Manual training split changed.")
    if {
        r["mouse_id"].rsplit("-", 1)[1] for r in roles["manual_validation"]
    } != {
        "013",
        "077",
    }:
        raise ValueError("Validation split changed.")
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "protocol.json").exists():
        raise FileExistsError("Supplemental protocol already locked.")
    write_csv(a.out / "selection.csv", selected)
    protocol = {
        "utc": datetime.now(UTC).isoformat(),
        "source_panel_sha256": digest(a.out / "selection.csv"),
        "teacher_sha256": WEIGHT_SHA256,
        "external_supervised_val_report_sha256": digest(
            ROOT / "reports/crypt_challenger_validation_sections.csv"
        ),
        ("design"): (
            "Train two new randomly initialized models with exactly the same "
            "weights initially, manual batches and Adam update count. Never "
            "initialize from a fitted student or change the released defaults."
        ),
        ("architecture"): (
            "Frozen independent 8-input, five-level U-Net architecture at 1 "
            "micrometre/pixel. Source native H&E and true masks are 0.5 "
            "micrometre/pixel."
        ),
        ("manual"): (
            "7 sections from three original train mice. Ignore every pixel "
            "outside expert mucosa, true gland mask threshold strictly >127. "
            "Per-step sample 3 manual patches balanced over mice and over "
            "crypt interior/border/nongland tissue."
        ),
        ("unlabeled"): (
            "First eight lexically sorted extra train mouse IDs outside all "
            "manual mice; first available unique original section per mouse. "
            "No original validation/test image enters training or weak labels."
        ),
        ("teacher_targets"): (
            "Published Shan teacher only; native uint8 probability cached by "
            "image and teacher hash. Nearest-neighbor resize to 1 um grid. "
            "Positive >=240 in candidate tissue, negative <=15 in candidate "
            "tissue AND within 30um of a positive. Ignore all other pixels. "
            "Candidate tissue = average optical density >0.07 dilated with "
            "radius 8um."
        ),
        ("training"): (
            "Seed 20261208, 128x128 patches. Uniform rotation over quadrants "
            "plus +/-12 degrees, optional reflection, zoom 0.90-1.10, "
            "crypt_features optical-density/stain jitter. Adam cosine decay "
            "0.0015 to 0.00015 over 480 steps. Same manual boundary-weighted "
            "BCE plus soft Dice in both arms. Teacher-assisted arm adds 0.30 "
            "times masked BCE plus soft Dice on one extra weak patch per "
            "update, BN frozen on that patch. Never use teacher confidence "
            "from manual or validation cases as training targets."
        ),
        ("stopping"): (
            "Prefer 480 fixed paired updates. Save both at 160,320,480. If "
            "06:47 UTC is reached choose the largest joint checkpoint already "
            "completed, independent of validation. Validation occurs only "
            "after both weights have been sealed. No threshold/hyperparameter "
            "search."
        ),
        ("metrics"): (
            "Native uint8 score strictly >127 inside expert mucosa for the "
            "four manual development validation sections only. Report native "
            "TP/FP/FN, precision, recall, Dice, and signed/absolute gland "
            "area error (mm2) plus signed crypt area fraction error "
            "(percentage points). Within each mouse average its sections; "
            "weight mice equally. Include the earlier 1800-step "
            "supervised-only development result for context. No test data, "
            "deployment change or statistical efficacy claim."
        ),
    }
    write_new(a.out / "protocol.json", protocol)
    write_new(
        a.out / "secondary_polygon_audit_protocol.json",
        {
            "utc": datetime.now(UTC).isoformat(),
            ("reference"): (
                "All original manual gland polygons intersected with the "
                "native gland mask and manual mucosa. Keep all nonempty "
                "intersections and count empty polygons separately."
            ),
            ("definition"): (
                "Record each reference polygon's native area and area "
                "overlapping predicted gland pixels. Report fractions with "
                "zero overlap and with at least half the polygon covered. A "
                "predicted region can overlap multiple gland polygons."
            ),
            ("scope"): (
                "The two matched models only. The historical baseline lacks a "
                "per-pixel pre-refit validation prediction archive."
            ),
        },
    )
    print(
        {k: [r["sample_id"] for r in v] for k, v in roles.items()}, flush=True
    )


def load_locked(a):
    """Verify sample and teacher digests and return the locked panel."""
    p = json.loads((a.out / "protocol.json").read_text(encoding="utf-8"))
    if digest(a.out / "selection.csv") != p["source_panel_sha256"]:
        raise ValueError("Study panel changed.")
    if digest(a.weights / "gland_unet.hdf5") != p["teacher_sha256"]:
        raise ValueError("Teacher changed.")
    return read_csv(a.out / "selection.csv")


def materials(a, panel):
    """Prepare manual targets and confidence-filtered teacher labels."""
    rng = np.random.default_rng(SEED + 11)
    manual = defaultdict(list)
    weak = defaultdict(list)
    details = []
    teacher = None

    def get_teacher():
        """Load the pretrained gland network on the first request for
        labels.
        """
        nonlocal teacher
        if teacher is None:
            teacher = load_gland_model(a.weights / "gland_unet.hdf5")
        return teacher

    for r in panel:
        if r["role"] == "manual_validation":
            continue
        path = a.data / r["image"]
        if digest(path) != r["sha256"]:
            raise ValueError(f"Source image differs: {path}")
        with Image.open(path) as im:
            small = crypt.working_rgb(np.asarray(im.convert("RGB")), 0.5)
        h, w = small.shape[:2]
        white = crypt.whitepoint(small)
        if r["role"] == "manual_train":

            def mask(name, directory=path.parent, size=(w, h)):
                """Resize a saved binary reference to the requested training
                grid.
                """
                with Image.open(directory / name) as im:
                    ar = np.asarray(im.convert("L"))
                return (
                    cv2.resize(ar, size, interpolation=cv2.INTER_NEAREST) > 127
                )

            known = mask("mucosa_mask.png")
            target = mask("gland_mask.png") & known
            edge = (
                cv2.morphologyEx(
                    target.astype(np.uint8),
                    cv2.MORPH_GRADIENT,
                    np.ones((5, 5), np.uint8),
                )
                > 0
            ) & known
            regions = [target, edge, known & ~target]
            group = manual
            teacher_key = ""
        else:
            confidence = cached_scores(path.parent, a.cache, get_teacher)
            teacher_key = hashlib.sha256(confidence.tobytes()).hexdigest()
            score = cv2.resize(
                confidence, (w, h), interpolation=cv2.INTER_NEAREST
            )
            density = np.zeros((h, w), np.float32)
            for channel in range(3):
                value = (small[:, :, channel].astype(np.float32) + 1) / (
                    white[channel] + 1
                )
                density -= np.log(np.clip(value, 0.008, 1)) / 3
            tissue = cv2.dilate(
                (density > 0.07).astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
            ).astype(bool)
            target = (score >= 240) & tissue
            distance = cv2.distanceTransform(
                (~target).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
            negative = (score <= 15) & tissue & (distance <= 30)
            known = target | negative
            regions = [target, negative]
            group = weak
        centers = []
        for region in regions:
            ids = np.flatnonzero(region)
            if len(ids) > 30000:
                ids = rng.choice(ids, 30000, replace=False)
            centers.append(ids)
        if any(not len(v) for v in centers):
            raise ValueError(
                (
                    "Locked source section lacks one required sampling "
                    f"stratum: {r['sample_id']}"
                )
            )
        group[r["mouse_id"]].append(
            (
                small,
                np.stack([target, known], axis=-1).astype(np.uint8),
                white,
                centers,
            )
        )
        details.append(
            {
                "sample_id": r["sample_id"],
                "role": r["role"],
                "grid_pixels": h * w,
                "positive_pixels": int(target.sum()),
                "known_pixels": int(known.sum()),
                "teacher_uint8_raster_sha256": teacher_key,
            }
        )
    write_csv(a.out / "training_pixel_counts.csv", details)
    return manual, weak


def draw(groups, rng, n, weak=False):
    """Sample mouse-balanced augmented crops and corresponding loss weights."""
    mice = sorted(groups)
    inputs = []
    truth = []
    valid = []
    weights = []
    for _ in range(n):
        items = groups[mice[rng.integers(len(mice))]]
        rgb, ref, white, centers = items[rng.integers(len(items))]
        h, w = rgb.shape[:2]
        index = (
            rng.choice(2, p=(0.55, 0.45))
            if weak
            else rng.choice(3, p=(0.35, 0.35, 0.30))
        )
        y, x = divmod(int(rng.choice(centers[index])), w)
        side = round(PATCH * rng.uniform(0.9, 1.1))
        oy = int(np.clip(y - side // 2 + rng.integers(-7, 8), 0, h - side))
        ox = int(np.clip(x - side // 2 + rng.integers(-7, 8), 0, w - side))
        z = np.s_[oy : oy + side, ox : ox + side]
        dim = (PATCH, PATCH)
        patch = cv2.resize(rgb[z], dim, interpolation=cv2.INTER_LINEAR)
        label = cv2.resize(ref[z], dim, interpolation=cv2.INTER_NEAREST)
        angle = int(rng.integers(4)) * 90 + rng.uniform(-12, 12)
        affine = cv2.getRotationMatrix2D(
            ((PATCH - 1) / 2, (PATCH - 1) / 2), angle, 1
        )
        patch = cv2.warpAffine(
            patch,
            affine,
            dim,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        label = cv2.warpAffine(
            label,
            affine,
            dim,
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if rng.random() < 0.5:
            patch, label = patch[:, ::-1], label[:, ::-1]
        target = label[:, :, 0]
        known = label[:, :, 1]
        weight = np.ones_like(target)
        if not weak:
            weight += cv2.morphologyEx(
                target, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)
            )
        inputs.append(crypt.crypt_features(patch, white, rng))
        truth.append(target)
        valid.append(known)
        weights.append(weight)
    return tuple(
        np.stack(arr).astype(np.float32, copy=False)
        for arr in (inputs, truth, valid, weights)
    )


def train(a):
    """Fit matched manual-only and teacher-assisted crypt networks."""
    import tensorflow as tf
    from colon_he.mucosa_context import save_network

    panel = load_locked(a)
    if (a.out / "training_finished.json").exists():
        raise FileExistsError("Both research models already frozen.")
    cv2.setNumThreads(1)
    tf.keras.utils.set_random_seed(SEED)
    manual, weak = materials(a, panel)
    models = [crypt.build_network(name) for name in GROUPS]
    models[1].set_weights(models[0].get_weights())
    initial = hashlib.sha256(
        b"".join(x.tobytes() for x in models[0].get_weights())
    ).hexdigest()
    if (
        initial
        != hashlib.sha256(
            b"".join(x.tobytes() for x in models[1].get_weights())
        ).hexdigest()
    ):
        raise ValueError("Student initialization differs.")

    def make_step(model, semi):
        """Build a gradient update for one model and supervision scheme."""
        opt = tf.keras.optimizers.Adam(
            tf.keras.optimizers.schedules.CosineDecay(0.0015, 480, alpha=0.1)
        )

        def loss(p, y, k, w):
            """Combine weighted pixel cross-entropy with masked soft Dice
            loss.
            """
            p = tf.clip_by_value(p[:, :, :, 0], 1e-6, 1 - 1e-6)
            w = k * w
            ce = -tf.reduce_sum(
                (y * tf.math.log(p) + (1 - y) * tf.math.log1p(-p)) * w
            ) / tf.maximum(1.0, tf.reduce_sum(w))
            dice = (2 * tf.reduce_sum(p * y * k, axis=(1, 2)) + 1) / (
                tf.reduce_sum((p + y) * k, axis=(1, 2)) + 1
            )
            return ce + 1 - tf.reduce_mean(dice)

        @tf.function(reduce_retracing=True)
        def step(m, u):
            """Update the model once using manual and optional teacher
            targets.
            """
            with tf.GradientTape() as tape:
                total = loss(model(m[0], training=True), *m[1:])
                if semi:
                    total += 0.30 * loss(model(u[0], training=False), *u[1:])
            opt.apply_gradients(
                zip(
                    tape.gradient(total, model.trainable_variables),
                    model.trainable_variables,
                )
            )
            return total

        return step

    updates = [make_step(models[0], False), make_step(models[1], True)]
    mrng = np.random.default_rng(SEED)
    urng = np.random.default_rng(SEED + 1)
    cache = a.cache / "paired-self-training"
    cache.mkdir(parents=True, exist_ok=True)
    dest = a.weights / "research" / "crypt_self_training"
    dest.mkdir(parents=True, exist_ok=True)
    finish = (
        datetime.fromisoformat(a.deadline_utc).timestamp()
        if a.deadline_utc
        else float("inf")
    )
    started = time.monotonic()
    accepted = 0
    for b in range(1, 481):
        batch = draw(manual, mrng, 3)
        aux = draw(weak, urng, 1, True)
        losses = [float(update(batch, aux)) for update in updates]
        if b == 1 or b % 40 == 0:
            print(
                b,
                "paired batches",
                round(time.monotonic() - started, 1),
                "s",
                losses,
                flush=True,
            )
        if b in CHECKPOINTS:
            for name, model in zip(GROUPS, models):
                save_network(model, cache / f"{name}-{b}.npz")
            accepted = b
        if time.time() >= finish:
            break
    if not accepted:
        raise RuntimeError(
            "No full joint checkpoint by the preregistered deadline."
        )
    hashes = {}
    for name in GROUPS:
        file = dest / f"{name}.npz"
        shutil.copyfile(cache / f"{name}-{accepted}.npz", file)
        hashes[name] = digest(file)
        write_new(
            dest / f"{name}.json",
            {
                "version": crypt.VERSION,
                "grid_mpp": crypt.TARGET_MPP,
                "score_threshold": 127,
                "weights": file.name,
                "sha256": hashes[name],
                "paired_steps": accepted,
                "research_only": True,
            },
        )
    write_new(
        a.out / "training_finished.json",
        {
            "utc": datetime.now(UTC).isoformat(),
            "seed": SEED,
            "common_initial_weights_sha256": initial,
            "selected_paired_steps": accepted,
            "hashes": hashes,
            "before_validation": True,
            "seconds_in_paired_updates": time.monotonic() - started,
        },
    )
    print("Both weights fixed at", accepted, "updates", flush=True)


def reference_polygon_coverage(folder, target, predicted):
    """Measure coverage within native manual polygons, conserving image
    memory.
    """
    outlines = json.loads(
        (folder / "gland_anno.json").read_text(encoding="utf-8")
    )
    from audit_crypt_polygons import polygon_measurements

    result = []
    for record in polygon_measurements(outlines, target, predicted):
        eligible = record["reference_pixels"]
        covered = record["overlapping_prediction_pixels"]
        result.append(
            {
                "annotation_id": record["polygon_id"],
                "eligible_pixels": eligible,
                "covered_pixels": covered,
                "coverage": record["covered_fraction"],
                "zero_overlap": int(covered == 0) if eligible else None,
                "at_least_half": int(2 * covered >= eligible)
                if eligible
                else None,
            }
        )
    return result


def measure_both(net, folder, mouse):
    """Measure pixel overlap and coverage of individual reference crypts."""
    from train_crypt_challenger import raw_section

    rgb, glands, mucosa = raw_section(folder)
    predicted = (crypt.crypt_challenger_scores(rgb, net, 0.5) > 127) & mucosa
    target = glands & mucosa
    tp = int((predicted & target).sum())
    ref, pred, n = int(target.sum()), int(predicted.sum()), int(mucosa.sum())
    stats = {
        "mouse_id": mouse,
        "sample_id": folder.name,
        "split": "val",
        "manual_mucosa_pixels": n,
        "true_positive": tp,
        "false_positive": pred - tp,
        "false_negative": ref - tp,
        "reference_gland_pixels": ref,
        "predicted_gland_pixels": pred,
        "dice": 2 * tp / (ref + pred) if ref + pred else 1.0,
        "iou": tp / (ref + pred - tp) if ref + pred else 1.0,
        "sensitivity": tp / ref if ref else None,
        "precision": tp / pred if pred else None,
        "crypt_fraction_error_pp": 100 * (pred - ref) / n,
    }
    return stats, reference_polygon_coverage(folder, target, predicted)


def mean_defined(rows, key):
    """Average the numeric measurements, skipping unavailable values."""
    values = [float(r[key]) for r in rows if r[key] not in (None, "")]
    return float(np.mean(values)) if values else None


def validate(a):
    """Compare both frozen models on held-out development annotations."""
    panel = load_locked(a)
    done = json.loads(
        (a.out / "training_finished.json").read_text(encoding="utf-8")
    )
    if (a.out / "summary.json").exists():
        raise FileExistsError("Validation already completed.")
    rows, polygon_rows = [], []
    cut = [r for r in panel if r["role"] == "manual_validation"]
    for name in GROUPS:
        dest = a.weights / "research" / "crypt_self_training"
        if digest(dest / f"{name}.npz") != done["hashes"][name]:
            raise ValueError("Frozen student differs.")
        model = crypt.load_crypt_challenger_model(dest / f"{name}.json")
        for r in cut:
            if digest(a.data / r["image"]) != r["sha256"]:
                raise ValueError("Validation image differs.")
            v, polygons = measure_both(
                model,
                (a.data / r["image"]).parent,
                r["mouse_id"].rsplit("-", 1)[1],
            )
            rows.append({"model": name, **v})
            polygon_rows.extend(
                dict(
                    model=name,
                    mouse_id=r["mouse_id"],
                    sample_id=r["sample_id"],
                    **p,
                )
                for p in polygons
            )
            print(name, r["sample_id"], "evaluated", flush=True)
    write_csv(a.out / "validation_polygon_coverage.csv", polygon_rows)
    per_mouse = []
    for name in GROUPS:
        for mouse in sorted({r["mouse_id"] for r in cut}):
            matched = [
                p
                for p in polygon_rows
                if p["model"] == name and p["mouse_id"] == mouse
            ]
            eligible = [p for p in matched if p["eligible_pixels"]]
            missing = sum(p["zero_overlap"] for p in eligible)
            covered = sum(p["at_least_half"] for p in eligible)
            per_mouse.append(
                {
                    "model": name,
                    "mouse_id": mouse,
                    "annotated": len(matched),
                    "eligible": len(eligible),
                    "empty": len(matched) - len(eligible),
                    "zero_overlap": missing,
                    "at_least_half": covered,
                    "pct_zero": 100 * missing / len(eligible)
                    if eligible
                    else None,
                    "pct_half": 100 * covered / len(eligible)
                    if eligible
                    else None,
                }
            )
    write_csv(a.out / "polygon_mice.csv", per_mouse)
    write_new(
        a.out / "polygon_summary.json",
        {
            name: {
                key: mean_defined(
                    [r for r in per_mouse if r["model"] == name], key
                )
                for key in ("pct_zero", "pct_half")
            }
            for name in GROUPS
        },
    )
    protocol = json.loads(
        (a.out / "protocol.json").read_text(encoding="utf-8")
    )
    hist = ROOT / "reports/crypt_challenger_validation_sections.csv"
    if digest(hist) != protocol["external_supervised_val_report_sha256"]:
        raise ValueError("Historical results changed.")
    for original in read_csv(hist):
        if original["sample_id"] not in {r["sample_id"] for r in cut}:
            raise ValueError("Historical sample differs.")
        rows.append({"model": "historical_supervised_1800", **original})
    metrics = (
        "dice",
        "sensitivity",
        "precision",
        "crypt_fraction_error_pp",
        "area_error_mm2",
        "absolute_area_error_mm2",
    )
    for r in rows:
        r["area_error_mm2"] = (
            (
                int(r["predicted_gland_pixels"])
                - int(r["reference_gland_pixels"])
            )
            * 0.5**2
            / 1e6
        )
        r["absolute_area_error_mm2"] = abs(r["area_error_mm2"])
    write_csv(a.out / "validation_sections.csv", rows)
    results = []
    summary = {}
    for name in (*GROUPS, "historical_supervised_1800"):
        for mouse in sorted(
            {r["mouse_id"] for r in rows if r["model"] == name}
        ):
            sr = [
                r
                for r in rows
                if r["model"] == name and r["mouse_id"] == mouse
            ]
            results.append(
                {
                    "model": name,
                    "mouse_id": mouse,
                    "sections": len(sr),
                    **{k: mean_defined(sr, k) for k in metrics},
                }
            )
        group = [r for r in results if r["model"] == name]
        summary[name] = {k: mean_defined(group, k) for k in metrics}
    write_csv(a.out / "validation_mice.csv", results)
    final = {
        "status": "research-only validation; no default changed",
        "paired_steps": done["selected_paired_steps"],
        "validation_mouse_count": 2,
        "validation_section_count": 4,
        "mouse_macro": summary,
        "paired_pseudo_minus_manual": {
            k: (
                summary[GROUPS[1]][k] - summary[GROUPS[0]][k]
                if summary[GROUPS[1]][k] is not None
                and summary[GROUPS[0]][k] is not None
                else None
            )
            for k in metrics
        },
    }
    write_new(a.out / "summary.json", final)
    print(json.dumps(final), flush=True)


def main():
    """Dispatch the lock, train, or validate phase of the paired study."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("lock", "train", "validate"))
    cli.add_argument(
        "--data", type=Path, default=ROOT.parent / "colon_data/shan"
    )
    cli.add_argument(
        "--out", type=Path, default=ROOT / "reports/self_training"
    )
    cli.add_argument("--weights", type=Path, default=ROOT / "weights")
    cli.add_argument("--cache", type=Path, default=ROOT / ".cache")
    cli.add_argument("--deadline-utc", default="")
    a = cli.parse_args()
    if a.phase == "lock":
        lock(a)
    elif a.phase == "train":
        train(a)
    else:
        validate(a)


if __name__ == "__main__":
    main()
