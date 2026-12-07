"""Test crypt area fraction on two held-out mice with manual masks."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he.glands import ROOT, load_gland_model
from colon_he.mucosa import load_mucosa_model, predict_mucosa
from colon_he.statistics import segmentation_counts
from crypt_validation import cached_scores, read_array


def metrics(predicted, reference):
    """Compute Dice overlap, treating two empty segmentation masks as equal."""
    tp, fp, fn = segmentation_counts(predicted, reference)
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0


def run(data, output):
    """Compare predicted crypt fractions with held-out manual delineations."""
    weights = ROOT / "weights"
    if not (weights / "analysis_freeze.json").is_file():
        raise ValueError("All deployed models must be frozen first.")
    if (output / "coverage_test.csv").exists():
        raise ValueError("Final coverage report already exists.")
    output.mkdir(exist_ok=True, parents=True)
    mucosa_model = load_mucosa_model()
    config = json.loads((weights / "gland_settings.json").read_text())
    cutoff = config["threshold"]
    backend = config.get("deployed_backend", "shan")
    gland_model = None

    def get_net():
        """Load the gland network on the first image that needs inference."""
        nonlocal gland_model
        if gland_model is None:
            gland_model = load_gland_model()
        return gland_model

    if backend == "independent":
        from colon_he.crypt_challenger import (
            load_crypt_challenger_model,
            crypt_challenger_scores,
        )

        challenger = load_crypt_challenger_model()
    folders = [
        p
        for p in sorted(data.iterdir())
        if p.is_dir() and p.name.split("_")[0].endswith(("-079", "-083"))
    ]
    if len(folders) != 3:
        raise ValueError("Expected exactly three reserved annotated sections.")
    rows = []
    for folder in folders:
        rgb = read_array(folder / "crop.png", "RGB")
        manual_mucosa = read_array(folder / "mucosa_mask.png", "L") > 0
        manual_crypt = (
            read_array(folder / "gland_mask.png", "L") > 0
        ) & manual_mucosa
        mucosa = predict_mucosa(rgb, 0.5, mucosa_model)
        score = (
            crypt_challenger_scores(rgb, challenger)
            if backend == "independent"
            else cached_scores(folder, ROOT / ".cache", get_net)
        )
        crypt = (score > cutoff) & mucosa
        if not np.any(mucosa):
            predicted_pct = None
        else:
            predicted_pct = float(
                100 * np.count_nonzero(crypt) / np.count_nonzero(mucosa)
            )
        reference_pct = float(
            100
            * np.count_nonzero(manual_crypt)
            / np.count_nonzero(manual_mucosa)
        )
        rows.append(
            dict(
                sample_id=folder.name,
                mouse_id=folder.name.split("_")[0].split("-")[-1],
                predicted_pct=predicted_pct,
                reference_pct=reference_pct,
                error_percentage_points=predicted_pct - reference_pct
                if predicted_pct is not None
                else None,
                end_to_end_crypt_dice=metrics(crypt, manual_crypt),
                mucosa_dice=metrics(mucosa, manual_mucosa),
                backend=backend,
            )
        )
    with (output / "coverage_test.csv").open(
        "x", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    group_errors = {}
    for mouse in sorted({r["mouse_id"] for r in rows}):
        errors = [
            abs(r["error_percentage_points"])
            for r in rows
            if r["mouse_id"] == mouse
            and r["error_percentage_points"] is not None
        ]
        group_errors[mouse] = float(np.mean(errors)) if errors else None
    values = [a for a in group_errors.values() if a is not None]
    totals = {
        "n_mice": len(group_errors),
        "n_images": len(rows),
        "n_measurable": sum(r["predicted_pct"] is not None for r in rows),
        "per_mouse_mean_absolute_error_pp": group_errors,
        "mouse_macro_mae_pp": float(np.mean(values)) if values else None,
    }
    (output / "coverage_test.json").write_text(
        json.dumps(totals, indent=2), encoding="utf-8"
    )
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "reports")
    args = p.parse_args()
    run(args.data, args.out)
