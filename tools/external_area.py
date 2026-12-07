"""Compare crypt area and epithelial injury on independent IMPC sections."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile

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
from PIL import Image
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.glands import (
    ROOT,
    TARGET_MPP,
    WEIGHT_SHA256,
    gland_scores,
    load_gland_model,
)
from colon_he.mucosa import load_mucosa_model, predict_mucosa
from fetch_shan import digest
from fetch_shan_cohort import write_csv

MASK_BOX = (0.83, 0.90, 0.97, 0.967)
N = 16
REPLICATES = 10000
SEED = 20261207


def table(path):
    """Read the prespecified external-area study table."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def unique_index(rows, column):
    """Index rows by one identifier and reject duplicates."""
    index = {r[column]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate source record for {column}.")
    return index


def select(data):
    """Choose by locked rank and image QC with no grade table in scope."""
    allowed = {
        r["specimen_id"]
        for r in table(data / "eligible_mice.csv")
        if r["split"] == "test"
    }
    in_scope = [
        r
        for r in table(data / "cohort_lock.csv")
        if r["split"] == "test"
        and r["section"] == "1"
        and r["specimen_id"] in allowed
    ]
    unique_index(in_scope, "specimen_id")
    audit = unique_index(
        [
            r
            for r in table(data / "pixel_audit.csv")
            if r["split"] == "test" and r["section"] == "1"
        ],
        "observation_id",
    )
    candidates = []
    for r in in_scope:
        q = audit.get(r["observation_id"])
        if q is None or q["ruler_200um_match"].lower() not in {
            "1",
            "true",
            "yes",
        }:
            continue
        if q["specimen_id"] != r["specimen_id"] or q["image"] != r["image"]:
            raise ValueError("Cohort and pixel-audit IDs disagree.")
        if (int(q["width"]), int(q["height"])) != (3664, 2748):
            continue
        bar = float(q["bar_px"])
        if 341 <= bar <= 343:
            candidates.append(
                {
                    k: r[k]
                    for k in (
                        "selection_rank",
                        "specimen_id",
                        "section",
                        "observation_id",
                        "image",
                    )
                }
                | {
                    "bar_px": bar,
                    "native_mpp": 200 / bar,
                    "native_rgb_sha256": q["native_rgb_sha256"],
                }
            )
    candidates.sort(key=lambda r: (int(r["selection_rank"]), r["specimen_id"]))
    if len(candidates) < N:
        raise ValueError(
            (
                f"Only {len(candidates)} cases meet the prespecified rule, "
                f"expected at least {N}."
            )
        )
    return candidates[:N], len(candidates)


def overlay_box(width, height):
    """Convert the fixed printed scale-bar region to native-pixel bounds."""
    x0, y0, x1, y1 = MASK_BOX
    return (
        math.floor(width * x0),
        math.floor(height * y0),
        math.ceil(width * x1),
        math.ceil(height * y1),
    )


def load_rgb(row, data):
    """Read both the native photo and a calibrated image without the ruler."""
    with Image.open(data / row["image"]) as im:
        if im.mode != "RGB" or im.size != (3664, 2748):
            raise ValueError(
                f"Unexpected native RGB input: {row['observation_id']}"
            )
        raw = np.array(im)
    h, w = raw.shape[:2]
    checksum = hashlib.sha256(b"RGB" + struct.pack(">II", w, h))
    checksum.update(raw)
    if checksum.hexdigest() != row["native_rgb_sha256"]:
        raise ValueError(
            (
                "Image differs from the eligible, audited file: "
                f"{row['observation_id']}"
            )
        )
    mpp = row["native_mpp"]
    mw, mh = round(w * mpp / TARGET_MPP), round(h * mpp / TARGET_MPP)
    unpainted = cv2.resize(raw, (mw, mh), interpolation=cv2.INTER_LINEAR)
    x0, y0, x1, y1 = overlay_box(w, h)
    raw[y0:y1, x0:x1] = 255
    masked_rgb = cv2.resize(raw, (mw, mh), interpolation=cv2.INTER_LINEAR)
    mx0, my0 = math.floor(x0 * mw / w), math.floor(y0 * mh / h)
    mx1, my1 = math.ceil(x1 * mw / w), math.ceil(y1 * mh / h)
    masked_rgb[my0:my1, mx0:mx1] = 255
    unit_mm2 = w * mpp / mw * h * mpp / mh * 1e-6
    return unpainted, masked_rgb, (mx0, my0, mx1, my1), unit_mm2


def measure(rgb, excluded, unit_mm2, gland, mucosa):
    """Measure crypt pixels within mucosa after excluding the ruler region."""
    mh, mw = rgb.shape[:2]
    mx0, my0, mx1, my1 = excluded
    mask = predict_mucosa(rgb, TARGET_MPP, mucosa)
    mask[my0:my1, mx0:mx1] = False
    denom = int(np.count_nonzero(mask))
    count = (
        int(np.count_nonzero(mask & (gland_scores(rgb, gland) > 127)))
        if denom
        else 0
    )
    return {
        "crypt_pixels": count,
        "mucosa_pixels": denom,
        "crypt_fraction": count / denom if denom else None,
        "crypt_mm2": count * unit_mm2,
        "mucosa_mm2": denom * unit_mm2,
        "model_width": mw,
        "model_height": mh,
        "image_status": "ok" if denom else "missing_predicted_mucosa",
        "zero_predicted_crypt": count == 0,
    }


def association(fractions, scores):
    """Estimate Spearman correlation and its mouse-bootstrap interval."""
    x, y = np.asarray(fractions, dtype=float), np.asarray(scores, dtype=float)
    empty = {
        "spearman_rho": None,
        "bootstrap_95_percentile": None,
        "bootstrap_attempted": 0,
        "bootstrap_valid": 0,
        "bootstrap_undefined": 0,
    }
    if len(x) < 3 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return empty
    point = float(spearmanr(x, y).statistic)
    ix = np.random.default_rng(SEED).integers(
        0, len(x), size=(REPLICATES, len(x))
    )
    xr, yr = rankdata(x[ix], axis=1), rankdata(y[ix], axis=1)
    xr -= xr.mean(axis=1, keepdims=True)
    yr -= yr.mean(axis=1, keepdims=True)
    den = np.sqrt((xr * xr).sum(axis=1) * (yr * yr).sum(axis=1))
    valid = den > 0
    values = (xr[valid] * yr[valid]).sum(axis=1) / den[valid]
    return {
        "spearman_rho": point,
        "bootstrap_95_percentile": np.quantile(values, [0.025, 0.975]).tolist()
        if len(values)
        else None,
        "bootstrap_attempted": REPLICATES,
        "bootstrap_valid": int(valid.sum()),
        "bootstrap_undefined": int((~valid).sum()),
    }


def atomic_json(path, data):
    """Write JSON in a staging directory and atomically replace the target."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "pending.json"
        pending.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        pending.replace(path)


def main():
    """Compare raw and color-corrected crypt areas on prespecified sections."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument(
        "--impc-freeze",
        required=True,
        type=Path,
        help="IMPC cohort's model freeze, established before grade access",
    )
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    parser.add_argument(
        "--cache", type=Path, default=ROOT / ".cache" / "impc-section1-area"
    )
    args = parser.parse_args()
    if (
        not args.impc_freeze.is_file()
        or args.impc_freeze.name != "impc_freeze.json"
    ):
        raise ValueError("Identify the independent IMPC analysis freeze.")
    freeze = json.loads(args.impc_freeze.read_text())
    if (
        digest(args.data / "eligible_mice.csv")
        != freeze["eligible_mice_sha256"]
    ):
        raise ValueError(
            (
                "The eligible-mouse inventory differs from the frozen "
                "IMPC population."
            )
        )
    from colon_he.camera import (
        load_camera_policy,
        prepare_segmentation_rgb,
        scale_color,
    )

    policy = load_camera_policy(args.weights)
    if not policy["settings_verified"]:
        raise ValueError(
            "Camera policy does not match the frozen segmentation settings."
        )
    qualified = bool(policy["qualified"])
    cv2.setNumThreads(1)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    selected, eligible = select(args.data)
    write_csv(out / "impc_area_sampling.csv", selected)
    gland_settings = json.loads(
        (args.weights / "gland_settings.json").read_text()
    )
    mucosa_settings = json.loads(
        (args.weights / "mucosa_model.json").read_text()
    )
    if (
        gland_settings["threshold"] != 127
        or gland_settings["color"] != "raw"
        or mucosa_settings.get("network_sha256")
        != "85175396aa8a7de6e68829749fe7c12370e1bb6d4648e02ca5f2d6bcac9a3b9e"
    ):
        raise ValueError("Expected frozen Shan and context-mucosa settings.")
    # The cache includes this script, model signatures and the native
    # calibration.
    method = hashlib.sha256(
        (
            digest(Path(__file__))
            + WEIGHT_SHA256
            + mucosa_settings["network_sha256"]
            + digest(ROOT / "colon_he/mucosa.py")
            + digest(ROOT / "colon_he/mucosa_context.py")
            + digest(ROOT / "colon_he/camera.py")
            + digest(args.weights / "camera_policy.json")
        ).encode()
    ).hexdigest()
    cache = args.cache / method
    cache.mkdir(parents=True, exist_ok=True)
    gland = mucosa = None
    measured = []
    for number, r in enumerate(selected, 1):
        dest = cache / f"{r['native_rgb_sha256']}_{r['bar_px']}.json"
        if dest.is_file():
            arms = json.loads(dest.read_text())
        else:
            if gland is None:
                gland = load_gland_model(args.weights / "gland_unet.hdf5")
                mucosa = load_mucosa_model(args.weights / "mucosa_model.json")
            unpainted, masked_rgb, excluded, unit = load_rgb(r, args.data)
            # Trigger on the intact model grid, before the white ruler
            # exclusion is introduced.
            decision = None
            if qualified:
                _, decision = prepare_segmentation_rgb(unpainted, policy)
            raw = measure(masked_rgb, excluded, unit, gland, mucosa)
            arms = {
                "raw": raw
                | {
                    "camera_status": "raw",
                    "camera_provenance": "",
                    "include_in_arm_summary": True,
                }
            }
            if qualified:
                status = decision["decision"]
                if status not in {"unchanged", "corrected", "review"}:
                    raise ValueError(f"Unexpected camera decision: {status}")
                # Apply the frozen LUT to the already masked raw input so both
                # arms see identical coordinates.
                corrected = (
                    measure(
                        scale_color(masked_rgb, decision["gains_rgb"]),
                        excluded,
                        unit,
                        gland,
                        mucosa,
                    )
                    if status == "corrected"
                    else raw
                )
                arms["camera_policy"] = corrected | {
                    "camera_status": status,
                    "camera_provenance": json.dumps(decision, sort_keys=True),
                    "include_in_arm_summary": status != "review",
                }
            atomic_json(dest, arms)
            print(
                f"Measured {number}/{N} eligible section-1 images", flush=True
            )
        measured.extend(
            r | {"arm": arm} | metrics for arm, metrics in arms.items()
        )

    # This is the first point that opens any clinical labels.
    label_file = args.data / "sealed" / "test_labels.csv"
    labels = unique_index(
        [r for r in table(label_file) if r["section"] == "1"], "specimen_id"
    )
    for row in measured:
        s = labels.get(row["specimen_id"], {}).get("section1_epithelium", "")
        value = (
            float(s)
            if s.strip().lower() not in {"", "nan", "none", "na", "null"}
            else None
        )
        if value is not None and not (0 <= value <= 3):
            raise ValueError("Section 1 epithelial score is outside 0–3.")
        row["section1_epithelium"] = value
    write_csv(out / "impc_area_sections.csv", measured)
    summary = {
        "eligible_canonical_test_mice_with_section1_ruler": eligible,
        "selected_mice": len(selected),
        "camera_qualified": qualified,
        "bootstrap_seed": SEED,
        "bootstrap_replicates": REPLICATES,
        "image_selection_sha256": digest(out / "impc_area_sampling.csv"),
        "segmentation_signature": method,
        "impc_freeze_sha256": digest(args.impc_freeze),
        "source_labels_sha256": digest(label_file),
    }
    for arm in dict.fromkeys(r["arm"] for r in measured):
        group = [r for r in measured if r["arm"] == arm]
        pairs = [
            r
            for r in group
            if r["section1_epithelium"] is not None
            and r["crypt_fraction"] is not None
            and r["include_in_arm_summary"]
        ]
        summary[arm] = {
            "paired_mice": len(pairs),
            "missing_mucosa": sum(r["crypt_fraction"] is None for r in group),
            "missing_scores": sum(
                r["section1_epithelium"] is None for r in group
            ),
            "zero_gland_with_mucosa": sum(
                r["zero_predicted_crypt"] and r["mucosa_pixels"] > 0
                for r in group
            ),
            "camera_status_counts": {
                s: sum(r["camera_status"] == s for r in group)
                for s in dict.fromkeys(r["camera_status"] for r in group)
            },
            **association(
                [r["crypt_fraction"] for r in pairs],
                [r["section1_epithelium"] for r in pairs],
            ),
        }
    atomic_json(out / "impc_area_association.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
