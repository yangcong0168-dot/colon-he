"""Cross-fit two affected mice using manually outlined mucosa."""

import argparse
import gc
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from fetch_impc_histology import read_csv, write_csv
from self_train_crypts import digest, mean_defined, write_new

DEV = {"002", "005", "013", "016", "077"}
HELD = ("002", "005")
ATTRS = ("atropic", "atropic_light", "atropic_severe")
STEPS = 720


ROOT = Path(__file__).resolve().parents[1]


def lock(a):
    """Seal the two-mouse atrophy cohort and cross-fitting protocol."""
    from colon_he.glands import WEIGHT_SHA256

    if (a.out / "protocol.json").exists():
        raise FileExistsError("Study already locked.")
    a.out.mkdir(parents=True, exist_ok=True)
    selected = []
    for record in read_csv(a.data / "manifest.csv"):
        mouse = record["mouse_id"].rsplit("-", 1)[1]
        if mouse not in DEV or record["split"] not in ("train", "val"):
            continue
        if (float(record["mpp_x"]), float(record["mpp_y"])) != (0.5, 0.5):
            raise ValueError("Expected native 0.5 µm square pixels.")
        item = {
            "mouse": mouse,
            "sample_id": record["sample_id"],
            "original_split": record["split"],
        }
        for field in (
            "image",
            "gland_annotation",
            "gland_mask",
            "mucosa_mask",
        ):
            item[field] = record[field]
            item[field + "_sha256"] = record[field + "_sha256"]
        selected.append(item)
    if len(selected) != 11 or {r["mouse"] for r in selected} != DEV:
        raise ValueError("Unexpected development panel.")
    selected.sort(key=lambda r: r["sample_id"])
    write_csv(a.out / "development_manifest.csv", selected)
    write_new(
        a.out / "protocol.json",
        {
            "utc": datetime.now(UTC).isoformat(),
            "stage": "locked before fitting either challenge model",
            "manifest_sha256": digest(a.out / "development_manifest.csv"),
            "published_teacher_sha256": WEIGHT_SHA256,
            "folds": {
                m: {
                    "hold_out_mouse": m,
                    "train_mice": sorted(DEV - {m}),
                    "train_sections": [
                        r["sample_id"] for r in selected if r["mouse"] != m
                    ],
                    "evaluation_sections": [
                        r["sample_id"] for r in selected if r["mouse"] == m
                    ],
                }
                for m in HELD
            },
            "fit": (
                "From-scratch independent five-level 8-input U-Net, seed "
                "317021 for each fold, 720 fixed Adam cosine updates, 4 "
                "manual 192x192 patches per step, 1 um/pixel. Same "
                "standard historical challenger train_model, "
                "augmentation and tissue-conditional supervised loss. No "
                "weak labels, pretraining, checkpoint selection or "
                "threshold tuning. Freeze both complete models before "
                "any challenge evaluation."
            ),
            "reference": (
                "0.5 um native pixels. Threshold scores strictly >127; "
                "both predicted and manual gland pixels intersect the "
                "original manual mucosa. Each source gland_anno.json "
                "polygon independently intersects this same manual gland "
                "union. Read all original source attributes; "
                "additionally report atropic, atropic_light, "
                "atropic_severe separately and combined, even if zero. "
                "Per true polygon, report exact zero overlap and "
                "coverage >=50%. Count all eligible polygons and report "
                "empty polygons."
            ),
            "report": (
                "Per animal, pool native TP/FP/FN across its sections "
                "for Dice, sensitivity, precision; report signed and "
                "absolute native section area errors. Tabulate gland "
                "coverage by mouse and original attribute. Also report "
                "section-average mouse metrics and descriptive "
                "equal-mouse means; no claim of population precision or "
                "external validation from two selected affected mice. A "
                "separate fixed Shan prediction uses the very same "
                "manual mucosa; published training overlap is possible. "
                "Reused development data cannot select a deployment "
                "model."
            ),
        },
    )


def checked_manifest(a):
    """Verify the sealed manifest digest before returning its sections."""
    proto = json.loads((a.out / "protocol.json").read_text(encoding="utf8"))
    if digest(a.out / "development_manifest.csv") != proto["manifest_sha256"]:
        raise ValueError("Locked panel changed.")
    return proto, read_csv(a.out / "development_manifest.csv")


def fit(a):
    """Fit each atrophy fold without the sections of its held-out mouse."""
    from colon_he.crypt_challenger import TARGET_MPP, THRESHOLD, VERSION
    from colon_he.mucosa_context import save_network
    from train_crypt_challenger import tf, train_model, training_sections

    protocol, records = checked_manifest(a)
    if (a.out / "freeze.json").exists() or any(a.weights.glob("hold_*.npz")):
        raise FileExistsError(
            "Use a new scratch location for a fresh challenge."
        )
    a.weights.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    hashes = {}
    for mouse in HELD:
        allowed = set(protocol["folds"][mouse]["train_mice"])
        for r in records:
            if r["mouse"] not in allowed:
                continue
            for field in ("image", "gland_mask", "mucosa_mask"):
                if digest(a.data / r[field]) != r[field + "_sha256"]:
                    raise ValueError(
                        f"Source differs in {r['sample_id']}: {field}"
                    )
        train = training_sections(
            a.data / "manual", ("train", "val"), allowed_mice=allowed
        )
        if set(train) != DEV - {mouse} or sum(map(len, train.values())) != len(
            protocol["folds"][mouse]["train_sections"]
        ):
            raise ValueError("Fold enrolment mismatch.")
        print("Fitting target", mouse, "on", sorted(train), flush=True)
        model = train_model(train, steps=STEPS)
        path = a.weights / f"hold_{mouse}.npz"
        save_network(model, path)
        hashes[mouse] = digest(path)
        write_new(
            path.with_suffix(".json"),
            {
                "version": VERSION,
                "grid_mpp": TARGET_MPP,
                "score_threshold": THRESHOLD,
                "weights": path.name,
                "sha256": hashes[mouse],
                "heldout_mouse": mouse,
                "train_mice": sorted(allowed),
                "research_only": True,
                "steps": STEPS,
            },
        )
        del model, train
        tf.keras.backend.clear_session()
        gc.collect()
    write_new(
        a.out / "freeze.json",
        {
            "utc": datetime.now(UTC).isoformat(),
            "before_challenge_evaluation": True,
            "both_model_sha256": hashes,
            "protocol_sha256": digest(a.out / "protocol.json"),
        },
    )
    print("Both folds frozen", flush=True)


def pixel_metrics(tp, fp, fn):
    """Compute Dice, sensitivity, and precision from pixel counts."""
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
    }


def polygon_counts(rows):
    """Count eligible manual polygons and their overlap with predictions."""
    eligible = [r for r in rows if r["reference_pixels"]]
    miss = sum(r["overlapping_prediction_pixels"] == 0 for r in eligible)
    half = sum(
        2 * r["overlapping_prediction_pixels"] >= r["reference_pixels"]
        for r in eligible
    )
    return {
        "annotated": len(rows),
        "eligible": len(eligible),
        "empty": len(rows) - len(eligible),
        "zero_overlap": miss,
        "at_least_half": half,
        "fraction_zero": miss / len(eligible) if eligible else None,
        "fraction_at_least_half": half / len(eligible) if eligible else None,
    }


def evaluate(a):
    """Compare frozen fold predictions with manual outlines and the teacher."""
    from audit_crypt_polygons import polygon_measurements
    from colon_he.crypt_challenger import (
        crypt_challenger_scores,
        load_crypt_challenger_model,
    )
    from colon_he.glands import load_gland_model
    from crypt_validation import cached_scores
    from train_crypt_challenger import raw_section

    protocol, records = checked_manifest(a)
    freeze = json.loads((a.out / "freeze.json").read_text(encoding="utf8"))
    if digest(a.out / "protocol.json") != freeze["protocol_sha256"] or set(
        freeze["both_model_sha256"]
    ) != set(HELD):
        raise ValueError(
            "Both frozen folds and original protocol are required."
        )
    if (a.out / "summary.json").exists():
        raise FileExistsError("Evaluation already completed.")
    if digest(a.teacher) != protocol["published_teacher_sha256"]:
        raise ValueError("Published Shan teacher differs.")
    cv2.setNumThreads(1)
    published = None

    def get_teacher():
        """Load the published gland network on its first use."""
        nonlocal published
        if published is None:
            published = load_gland_model(a.teacher)
        return published

    models = {}
    for m in HELD:
        path = a.weights / f"hold_{m}.npz"
        spec = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if (
            digest(path) != freeze["both_model_sha256"][m]
            or spec["heldout_mouse"] != m
            or set(spec["train_mice"]) != DEV - {m}
        ):
            raise ValueError(f"Mismatched excluded mouse or weights for {m}.")
        models[m] = load_crypt_challenger_model(path.with_suffix(".json"))
    polygons, sections = [], []
    for r in records:
        m = r["mouse"]
        if m not in HELD:
            continue
        for field in (
            "image",
            "gland_annotation",
            "gland_mask",
            "mucosa_mask",
        ):
            if digest(a.data / r[field]) != r[field + "_sha256"]:
                raise ValueError(
                    f"Reference changed in {r['sample_id']}, {field}"
                )
        folder = (a.data / r["image"]).parent
        rgb, glands, mucosa = raw_section(folder)
        target = glands & mucosa
        outlines = json.loads(
            (a.data / r["gland_annotation"]).read_text(encoding="utf8")
        )
        for name in ("heldout_mouse_unet", "published_shan"):
            if name == "heldout_mouse_unet":
                score = crypt_challenger_scores(rgb, models[m], 0.5)
            else:
                score = cached_scores(folder, a.cache, get_teacher)
            pred = (score > 127) & mucosa
            tp = int((pred & target).sum())
            nref, npred, area = (
                int(target.sum()),
                int(pred.sum()),
                int(mucosa.sum()),
            )
            fp, fn = npred - tp, nref - tp
            group = {"model": name, "mouse_id": m, "sample_id": r["sample_id"]}
            delta = (npred - nref) * 0.5**2 / 1e6
            sections.append(
                {
                    **group,
                    "manual_mucosa_pixels": area,
                    "true_positive": tp,
                    "false_positive": fp,
                    "false_negative": fn,
                    "area_error_mm2": delta,
                    "absolute_area_error_mm2": abs(delta),
                    **pixel_metrics(tp, fp, fn),
                }
            )
            polygons.extend(
                {**group, **p}
                for p in polygon_measurements(outlines, target, pred)
            )
        print("Evaluated both models on", r["sample_id"], flush=True)
    write_csv(a.out / "sections.csv", sections)
    write_csv(a.out / "polygons.csv", polygons)
    attributes = sorted(
        {r["original_attribute"] for r in polygons} | set(ATTRS)
    )
    by_attribute = []
    animals = []
    for name in ("heldout_mouse_unet", "published_shan"):
        for m in HELD:
            sel = [
                r
                for r in polygons
                if r["model"] == name and r["mouse_id"] == m
            ]
            for attr in [*attributes, "ALL_ATROPIC", "ALL"]:
                if attr == "ALL":
                    source = sel
                elif attr == "ALL_ATROPIC":
                    source = [
                        r for r in sel if r["original_attribute"] in ATTRS
                    ]
                else:
                    source = [
                        r for r in sel if r["original_attribute"] == attr
                    ]
                by_attribute.append(
                    {
                        "model": name,
                        "mouse_id": m,
                        "attribute": attr,
                        **polygon_counts(source),
                    }
                )
            group = [
                r
                for r in sections
                if r["model"] == name and r["mouse_id"] == m
            ]
            pooled = [
                sum(r[x] for r in group)
                for x in ("true_positive", "false_positive", "false_negative")
            ]
            means = {
                f"mean_section_{k}": mean_defined(group, k)
                for k in (
                    "dice",
                    "sensitivity",
                    "precision",
                    "area_error_mm2",
                    "absolute_area_error_mm2",
                )
            }
            animals.append(
                {
                    "model": name,
                    "mouse_id": m,
                    "sections": len(group),
                    "true_positive": pooled[0],
                    "false_positive": pooled[1],
                    "false_negative": pooled[2],
                    **{
                        f"pooled_{k}": v
                        for k, v in pixel_metrics(*pooled).items()
                    },
                    **means,
                }
            )
    write_csv(a.out / "mice.csv", animals)
    write_csv(a.out / "by_mouse_and_attribute.csv", by_attribute)
    end = {
        "utc": datetime.now(UTC).isoformat(),
        "evaluation": (
            "Crypt predictions evaluated only inside manually outlined mucosa."
        ),
        "mice": 2,
        "sections": len(sections) // 2,
        "native_mpp": 0.5,
        "groups": {},
    }
    for name in ("heldout_mouse_unet", "published_shan"):
        arm = [r for r in animals if r["model"] == name]
        ref = [
            r
            for r in polygons
            if r["model"] == name and r["original_attribute"] in ATTRS
        ]
        end["groups"][name] = {
            "mouse_mean_of_pooled": {
                k: mean_defined(arm, f"pooled_{k}")
                for k in ("dice", "sensitivity", "precision")
            },
            "mouse_mean_of_section_means": {
                k: mean_defined(arm, f"mean_section_{k}")
                for k in (
                    "dice",
                    "sensitivity",
                    "precision",
                    "area_error_mm2",
                    "absolute_area_error_mm2",
                )
            },
            "all_atropic_pooled": polygon_counts(ref),
        }
    write_new(a.out / "summary.json", end)


def main():
    """Dispatch the selected cohort-locking, fitting, or evaluation stage."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("lock", "fit", "evaluate"))
    cli.add_argument(
        "--data", type=Path, default=ROOT.parent / "colon_data/shan"
    )
    cli.add_argument(
        "--out", type=Path, default=ROOT / "reports/atrophy_challenge"
    )
    cli.add_argument(
        "--weights", type=Path, default=ROOT / "weights/research/atrophy_loo"
    )
    cli.add_argument(
        "--teacher", type=Path, default=ROOT / "weights/gland_unet.hdf5"
    )
    cli.add_argument("--cache", type=Path, default=ROOT / ".cache")
    args = cli.parse_args()
    if args.phase == "lock":
        lock(args)
    elif args.phase == "fit":
        fit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
