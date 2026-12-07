"""
Study relatedness, acquisition date and input resolution without using
test outcomes.

These are supplementary analyses conducted after model selection. The
deployed IMPC model and the prespecified final test remain unchanged.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he import impc, transfer
from train_impc import Features, ROOT, evaluate, fit_candidate, load, read_rows


def group_hash(value):
    """Assign a stable five-way development fold from the litter identifier."""
    return (
        int(
            hashlib.sha256(
                ("impc-dev-litter-sensitivity-v1:" + value).encode()
            ).hexdigest()[:8],
            16,
        )
        % 5
    )


def train_only_stress(data, model):
    """Evaluate fixed ridge settings using grouped training-only holdouts."""
    if model["kind"] != "ridge":
        raise ValueError(
            (
                "This sensitivity analysis describes the selected linear "
                "ridge estimator."
            )
        )
    train = load(data, "train", Features(ROOT / ".cache/impc"), "section")
    rows, ids, y = train["rows"], train["ids"], train["y"]
    x = train["x"][model["feature_set"]]
    litter = np.array(
        [r["litter_id"] or ("mouse-" + r["mouse_id"]) for r in rows]
    )
    dates = np.array([r["experiment_date"] for r in rows])
    if any(
        len(set(dates[ids == m])) != 1 or len(set(litter[ids == m])) != 1
        for m in set(ids)
    ):
        raise ValueError("Conflicting grouping keys for the same animal.")
    groups = np.array([group_hash(v) for v in litter])
    records = []
    pooled = np.full(len(y), np.nan)

    def fit_score(label, selected, fit_mask):
        """Fit the selected training rows and predict the held-out rows."""
        fitted = fit_candidate(
            x[fit_mask], y[fit_mask], ids[fit_mask], "ridge", model["penalty"]
        )
        pred = np.clip(impc.model_scores(x[selected], fitted), 0, 3)
        metrics = evaluate(ids[selected], y[selected], pred)
        baseline = evaluate(
            ids[selected], y[selected], np.full(len(pred), fitted["intercept"])
        )
        rec = {
            "split": label,
            "fit_mice": len(set(ids[fit_mask])),
            "eval_mice": len(set(ids[selected])),
            "eval_sections": len(pred),
            "mae": metrics["single_section_mouse_macro_mae"],
            "mean_baseline_mae": baseline["single_section_mouse_macro_mae"],
            "exact_rounded_grade_accuracy": metrics[
                "exact_rounded_grade_accuracy_mouse_macro"
            ],
        }
        records.append(rec)
        return pred

    for fold in range(5):
        selected = groups == fold
        if set(litter[selected]) & set(litter[~selected]):
            raise ValueError("Related litter split.")
        pooled[selected] = fit_score(
            f"litter-fold-{fold + 1}", selected, ~selected
        )
    unique_dates = sorted(set(q for q in dates if q))
    last = unique_dates[-max(1, int(np.ceil(len(unique_dates) * 0.2))) :]
    late = np.isin(dates, last)
    available = dates != ""
    fit_score("latest-recorded-dates", late, available & ~late)
    return {
        "scope": (
            "Only the original training animals. Fixed released "
            "architecture and settings; post-selection sensitivity."
        ),
        "n_original_train_mice": len(set(ids)),
        "litter_strata": len(set(litter)),
        "folds": records,
        "litter_crossvalidation_pooled": evaluate(ids, y, pooled),
        "temporal_substudy": {
            "first_new_date": last[0],
            "n_reserved_dates": len(last),
            "n_available_dates": len(unique_dates),
        },
    }


def resolution_stress(data, model):
    """Simulate lower sampling resolution at a fixed physical field size."""
    if model["kind"] == "fine_tuned_ring":
        raise ValueError(
            "This study compares the released multiscale image-feature model."
        )
    rows = read_rows(data, "val")
    one = {r["mouse_id"]: r for r in rows if r["section"] == "1"}
    # At most 48 independent mice, selected by pre-existing acquisition rank
    # alone.
    chosen = sorted(one.values(), key=lambda r: int(r["selection_rank"]))[:48]
    encoder = transfer.load_encoder()
    ids = np.array([r["mouse_id"] for r in chosen])
    y = np.array([float(r["epithelium"]) for r in chosen])
    estimates = {
        k: [] for k in ("native", "half_linear", "quarter_linear", "tinted")
    }
    for index, row in enumerate(chosen):
        from PIL import Image

        with Image.open(data / row["image"]) as img:
            full = np.asarray(img.convert("RGB"))
            h, w = full.shape[:2]
        ordinary = impc.imread(data / row["image"])
        # Native inference uses the usual optimized JPEG reader. Half/quarter
        # views use area downsampling from original decoded pixels without
        # cropping.
        variants = {
            "native": ordinary,
            "half_linear": cv2.resize(
                full, (w // 2, h // 2), interpolation=cv2.INTER_AREA
            ),
            "quarter_linear": cv2.resize(
                full, (w // 4, h // 4), interpolation=cv2.INTER_AREA
            ),
            "tinted": np.rint(
                ordinary * np.array([250, 172, 155], dtype=np.float32) / 255
            ).astype(np.uint8),
        }
        for key, rgb in variants.items():
            x = impc.combine(
                impc.feature_blocks(rgb, encoder), model["feature_set"]
            )
            estimates[key].append(
                float(np.clip(impc.model_scores(x, model)[0], 0, 3))
            )
        if index % 12 == 11:
            print("Resolution/color paired images", index + 1, flush=True)
    results = {k: evaluate(ids, y, np.array(v)) for k, v in estimates.items()}
    for k in estimates:
        results[k]["mean_absolute_change_from_native"] = float(
            np.mean(np.abs(np.asarray(estimates[k]) - estimates["native"]))
        )
    per = []
    for i, row in enumerate(chosen):
        per.append(
            {
                "mouse_id": row["mouse_id"],
                "sample_id": row["sample_id"],
                "epithelium": y[i],
                **{k: estimates[k][i] for k in estimates},
            }
        )
    return {
        "scope": (
            "48 validation mice, first eligible section 1 by locked "
            "selection rank. Paired post-selection acquisition "
            "sensitivity."
        ),
        "conditions": results,
    }, per


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("analysis", choices=("relatedness", "resolution"))
    p.add_argument("--out", type=Path, default=ROOT / "reports")
    a = p.parse_args()
    model = json.loads(
        (ROOT / "weights/impc_injury.json").read_text(encoding="utf-8")
    )
    if not (ROOT / "weights/impc_freeze.json").exists():
        p.exit(2, "Freeze the primary IMPC model first.\n")
    if a.analysis == "relatedness":
        result = train_only_stress(a.data, model)
    else:
        result, detail = resolution_stress(a.data, model)
        with (a.out / "impc_resolution_sections.csv").open(
            "x", newline="", encoding="utf-8"
        ) as f:
            w = csv.DictWriter(f, fieldnames=detail[0])
            w.writeheader()
            w.writerows(detail)
    with (a.out / f"impc_dev_{a.analysis}.json").open(
        "x", encoding="utf-8"
    ) as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("Completed development-only", a.analysis, flush=True)
