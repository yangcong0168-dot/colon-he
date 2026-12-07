"""Freeze crypt predictions before reading 20 independent IMPC scores."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.update(
    {
        "TF_NUM_INTRAOP_THREADS": "3",
        "TF_NUM_INTEROP_THREADS": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from colon_he import analysis, camera
from colon_he.crypt_challenger import (
    crypt_challenger_scores,
    load_crypt_challenger_model,
)
from colon_he.glands import ROOT, gland_scores, load_gland_model
from colon_he.image_input import load_section
from colon_he.mucosa import load_mucosa_model, predict_mucosa
from external_area import association, atomic_json, table
from fetch_shan import digest
from fetch_shan_cohort import write_csv

ARMS = ("shan_camera", "independent_whitepoint")
SAMPLE_SHA = "842d479402d2c31840aee4e7321b7891995ccd11b15f43e8a87d6751e1d9b9b5"


def section_records(source, audit, root, models):
    """Measure both crypt models on one scale-verified replication photo."""
    obs = source["observation_id"]
    q = audit[obs]
    if (
        q["specimen_id"] != source["specimen_id"]
        or q["image"] != source["image"]
    ):
        raise ValueError("Image audit does not match the locked selection.")
    start = time.perf_counter()
    base = {
        k: source[k]
        for k in ("specimen_id", "section", "observation_id", "image")
    }
    base.update(
        bar_px=q["bar_px"],
        native_mpp=None,
        mucosa_pixels=None,
        crypt_pixels=None,
        raw_fraction=None,
        released_fraction=None,
        mucosa_frame_fraction=None,
        glass_fraction=None,
        glass_rgb=None,
        gains_rgb=None,
        color_action=None,
        color_eligible=False,
        extent_review=None,
        tissue_precheck=None,
        partial_field=None,
        status=None,
        arm_seconds=None,
        section_seconds=None,
    )
    if (
        q["ruler_200um_match"].lower() not in {"true", "1", "yes"}
        or not q["bar_px"]
    ):
        return [
            base
            | {
                "arm": arm,
                "status": "unverified_ruler",
                "section_seconds": time.perf_counter() - start,
            }
            for arm in ARMS
        ]
    if digest(root / source["image"]) != q["source_jpeg_sha256"]:
        raise ValueError(
            "Replication input no longer matches its pixel audit."
        )
    mpp = 200 / float(q["bar_px"])
    path = root / source["image"]
    sec = load_section(path, mpp)
    pitch = math.sqrt(sec.mpp_x * sec.mpp_y)
    sufficient = analysis.tissue_evidence(analysis._preview(path, mpp, None))[
        "sufficient"
    ]
    standard_rgb, info = camera.prepare_segmentation_rgb(
        sec.rgb, models["policy"]
    )
    glass = np.asarray(info["bright_glass_rgb"], dtype=float)
    eligible = info["glass_fraction"] >= 0.05 and np.min(glass) >= 100
    custom_gains = 255 / glass if eligible else np.ones(3)
    custom_rgb = (
        camera.scale_color(sec.rgb, custom_gains) if eligible else sec.rgb
    )
    partial = analysis.grade_disposition(
        sec.source_size, sec.source_mpp_x, sec.source_mpp_y, info["decision"]
    )["partial_field"]
    records = []
    for idx, (arm, rgb, color_ok, action, gains) in enumerate(
        (
            (
                ARMS[0],
                standard_rgb,
                info["decision"] != "review",
                info["decision"],
                info["gains_rgb"],
            ),
            (
                ARMS[1],
                custom_rgb,
                bool(eligible),
                "whitepoint" if eligible else "review_whitepoint",
                custom_gains.tolist(),
            ),
        )
    ):
        arm_start = time.perf_counter()
        mask = predict_mucosa(rgb, pitch, models["mucosa"])
        labels = (
            (
                gland_scores(rgb, models["gland"])
                if idx == 0
                else crypt_challenger_scores(rgb, models["challenger"], pitch)
            )
            if mask.any()
            else None
        )
        mu = int(mask.sum())
        gc = int(np.count_nonzero((labels > 127) & mask)) if mu else 0
        frac = gc / mu if mu else None
        frame_frac = mu / mask.size
        extent = (
            not partial
            and info["stable_glass"]
            and frame_frac >= 0.95
            and info["glass_fraction"] >= 0.05
            and frame_frac + info["glass_fraction"] > 1.05 + 1e-12
        )
        reasons = [
            s
            for flag, s in (
                (not sufficient, "insufficient_tissue"),
                (partial, "partial_field"),
                (not color_ok, "review_color"),
                (not mu, "missing_mucosa"),
                (extent, "review_mucosa_extent"),
                (bool(mu and gc == 0), "review_no_detected_crypts"),
            )
            if flag
        ]
        records.append(
            base
            | {
                "arm": arm,
                "native_mpp": mpp,
                "mucosa_pixels": mu,
                "crypt_pixels": gc,
                "raw_fraction": frac,
                "released_fraction": None if reasons else frac,
                "mucosa_frame_fraction": frame_frac,
                "glass_fraction": info["glass_fraction"],
                "glass_rgb": json.dumps(glass.tolist()),
                "gains_rgb": json.dumps(gains),
                "color_action": action,
                "color_eligible": color_ok,
                "extent_review": bool(extent),
                "tissue_precheck": bool(sufficient),
                "partial_field": bool(partial),
                "status": "|".join(reasons) if reasons else "available",
                "arm_seconds": time.perf_counter() - arm_start,
            }
        )
    elapsed = time.perf_counter() - start
    for r in records:
        r["section_seconds"] = elapsed
    return records


def main():
    """Seal crypt measurements and compare them with epithelial scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT.parent / "colon_data/impc_replication",
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "reports/crypt_replication"
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=ROOT / "reports/impc_replication/sections.csv",
    )
    a = parser.parse_args()
    cv2.setNumThreads(1)
    if digest(a.out / "sampling.csv") != SAMPLE_SHA:
        raise ValueError(
            "Case selection differs from the predetermined 20 specimens."
        )
    selected = table(a.out / "sampling.csv")
    audit = {r["observation_id"]: r for r in table(a.data / "pixel_audit.csv")}
    pending = a.out / "pending.json"
    state = json.loads(pending.read_text()) if pending.exists() else []
    done = {r["observation_id"] for r in state}
    needed = [r for r in selected if r["observation_id"] not in done]
    if needed:
        models = {
            "policy": camera.load_camera_policy(),
            "mucosa": load_mucosa_model(),
            "gland": load_gland_model(),
            "challenger": load_crypt_challenger_model(),
        }
        for r in needed:
            state.extend(section_records(r, audit, a.data, models))
            atomic_json(pending, state)
            print(
                (
                    f"Locked {len(state) // 2}/20 case measurements, last "
                    f"case {state[-1]['section_seconds']:.1f}s"
                ),
                flush=True,
            )
    if len(state) != 40:
        raise ValueError("Incomplete paired-arm measurements.")
    prediction_file = a.out / "predictions.csv"
    write_csv(prediction_file, state)
    lock = {
        "predictions_sha256": digest(prediction_file),
        "sampling_sha256": SAMPLE_SHA,
        "protocol_sha256": digest(a.out / "protocol.json"),
        "code_sha256": digest(Path(__file__)),
        "lock_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_json(a.out / "predictions_locked.json", lock)
    # Only now read the section-level outcomes, joining on all three source
    # keys.
    lookup = {
        (r["specimen_id"], r["section"], r["observation_id"]): r[
            "epithelium_reference"
        ]
        for r in table(a.scores)
    }
    for r in state:
        v = lookup.get(
            (r["specimen_id"], r["section"], r["observation_id"]), ""
        )
        r["epithelium_reference"] = float(v) if v else None
    write_csv(a.out / "scored_sections.csv", state)
    report = {
        "selected_mice": 20,
        "predictions_sha256": lock["predictions_sha256"],
        "outcome_source_sha256": digest(a.scores),
        "bootstrap_mice": 10000,
        "seed": 20261207,
        "arms": {},
    }
    for arm in ARMS:
        rows = [r for r in state if r["arm"] == arm]
        result = {
            "release_status_counts": dict(Counter(r["status"] for r in rows)),
            "raw_zero_count": sum(r["raw_fraction"] == 0 for r in rows),
            "missing_scores": sum(
                r["epithelium_reference"] is None for r in rows
            ),
            "compute_seconds": sum(r["arm_seconds"] or 0 for r in rows),
        }
        for field in ("raw_fraction", "released_fraction"):
            pairs = [
                r
                for r in rows
                if r[field] is not None
                and r["epithelium_reference"] is not None
            ]
            assoc = association(
                [r[field] for r in pairs],
                [r["epithelium_reference"] for r in pairs],
            )
            result[field] = {
                "coverage": len(pairs),
                "status": "measurable"
                if assoc["spearman_rho"] is not None
                else "unmeasurable",
                **assoc,
            }
        report["arms"][arm] = result
    elapsed = sum(r["section_seconds"] for r in state if r["arm"] == ARMS[0])
    report.update(
        total_measurement_seconds=elapsed, mice_per_minute=20 * 60 / elapsed
    )
    atomic_json(a.out / "results.json", report)
    print(json.dumps(report, indent=2))
    pending.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
