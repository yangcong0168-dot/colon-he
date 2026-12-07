"""Assess mouse-cluster uncertainty and Shan reference-score precision."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.severity import band
from colon_he.statistics import BANDS


def records(path):
    """Read the frozen grade predictions or source reference table."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run(data, reports):
    """Measure uncertainty from mouse sampling and digitized Shan grades."""
    rows = records(reports / "grade_test_sections.csv")
    reference = {
        r["mouse_id"]: r for r in records(data / "figure9_labels_test.csv")
    }
    values = []
    truth_counts = np.zeros(3, int)
    tbl = np.zeros((3, 3), float)
    for mouse in sorted(reference):
        r = reference[mouse]
        y = float(r["epithelial_change_z"])
        low = float(r["z_digitization_low"])
        high = float(r["z_digitization_high"])
        pred = np.array(
            [
                float(row["single_section_estimate_z"])
                for row in rows
                if row["mouse_id"] == mouse
            ]
        )
        if not len(pred) or not low <= y <= high:
            raise ValueError("Incompatible predictions or reference interval.")
        truth = BANDS.index(band(y))
        truth_counts[truth] += 1
        for p in pred:
            tbl[truth, BANDS.index(band(p))] += 1 / len(pred)
        # The same unknown reference value applies to every section of a mouse.
        best = float(np.clip(np.median(pred), low, high))
        bounds = [
            np.abs(pred - best).mean(),
            max(np.abs(pred - low).mean(), np.abs(pred - high).mean()),
        ]
        values.append(
            [
                np.abs(pred - y).mean(),
                np.mean([band(v) == band(y) for v in pred]),
                *bounds,
            ]
        )
    m = np.array(values)
    rng = np.random.default_rng(20261207)
    boot = m[rng.integers(0, len(m), (10000, len(m)))].mean(axis=1)
    q = np.percentile(boot, [2.5, 97.5], axis=0)
    obj = {
        "n_mice": len(m),
        "n_images": len(rows),
        "true_mouse_band_support": dict(zip(BANDS, map(int, truth_counts))),
        "mouse_weighted_single_section_confusion": tbl.tolist(),
        "descriptive_always_lower_accuracy": float(truth_counts[0] / len(m)),
        "single_section_mae_cluster_bootstrap_95pct": q[:, 0].tolist(),
        "single_section_band_accuracy_cluster_bootstrap_95pct": q[
            :, 1
        ].tolist(),
        "single_section_mae_range_from_digitization_intervals": m[:, 2:]
        .mean(axis=0)
        .tolist(),
        "reference_band_may_change_with_digitization": sum(
            band(float(r["z_digitization_low"]))
            != band(float(r["z_digitization_high"]))
            for r in reference.values()
        ),
        "note": (
            "Five clusters and no middle reference grade. Intervals "
            "describe this small empirical sample."
        ),
    }
    with (reports / "grade_test_uncertainty.json").open(
        "x", encoding="utf-8"
    ) as f:
        json.dump(obj, f, indent=2)
    print(json.dumps(obj, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument(
        "--reports",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports",
    )
    a = p.parse_args()
    run(a.data, a.reports)
