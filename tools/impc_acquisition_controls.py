"""Compare simple acquisition predictors to the published-image estimator
on development mice.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he import impc
from train_impc import evaluate, fit_candidate, read_rows

ROOT = Path(__file__).resolve().parents[1]


def optics(path):
    # Only six nonspatial color summaries are retained. The brightest material
    # can include pale tissue in a tightly cropped photograph.
    """Measure the median and dispersion of the bright background in RGB."""
    with Image.open(path) as source:
        source.draft("RGB", (480, 360))
        pixels = np.asarray(
            source.convert("RGB").resize((192, 144), Image.Resampling.BOX)
        )
    patch = pixels[7:125, 9:181].reshape(-1, 3)
    luminance = patch @ np.array([0.2126, 0.7152, 0.0722])
    selected = patch[luminance >= np.quantile(luminance, 0.98)]
    median = np.median(selected, axis=0)
    spread = np.median(np.abs(selected - median), axis=0)
    return np.r_[median, spread]


def encode(meta, names):
    """Encode section number and acquisition dates as indicator variables."""
    return np.array(
        [
            [float(row["section"] == "2")]
            + [float(row["experiment_date"][:10] == d) for d in names]
            for row in meta
        ]
    )


def run(folder, report):
    """Fit acquisition controls on training mice and evaluate validation
    photos.
    """
    train, val = (read_rows(folder, split) for split in ("train", "val"))
    if set(r["mouse_id"] for r in train) & set(r["mouse_id"] for r in val):
        raise ValueError("Development splits overlap.")
    optical = []
    for rows in (train, val):
        with ThreadPoolExecutor(max_workers=5) as pool:
            optical.append(
                np.stack(
                    list(pool.map(optics, [folder / r["image"] for r in rows]))
                )
            )
    dates = sorted({r["experiment_date"][:10] for r in train})
    date_train, date_val = (encode(rows, dates) for rows in (train, val))
    ids_train, ids_val = (
        np.array([r["mouse_id"] for r in rows]) for rows in (train, val)
    )
    y_train, y_val = (
        np.array([float(r["epithelium"]) for r in rows])
        for rows in (train, val)
    )
    results = {}
    detail = [
        dict(
            mouse_id=r["mouse_id"],
            observation_id=r["sample_id"],
            section=r["section"],
            reference=float(r["epithelium"]),
        )
        for r in val
    ]
    models = (
        ("bright_field_color", *optical),
        ("recorded_date_section", date_train, date_val),
        (
            "combined_acquisition",
            np.c_[optical[0], date_train],
            np.c_[optical[1], date_val],
        ),
    )
    for label, x_train, x_val in models:
        fitted = fit_candidate(x_train, y_train, ids_train, "ridge", 100.0)
        score = np.clip(impc.model_scores(x_val, fitted), 0, 3)
        results[label] = evaluate(ids_val, y_val, score, bootstrap=True)
        for row, pred in zip(detail, score):
            row[label] = float(pred)
    report.mkdir(parents=True, exist_ok=False)
    doc = dict(
        scope=(
            "Post-selection acquisition control. Fit on 441 original train "
            "mice and evaluate on 139 original validation mice. No primary "
            "test input or score accessed."
        ),
        bright_field_color=(
            "RGB channel medians and median absolute deviations across the "
            "brightest 2% of central pixels; no spatial features or tissue "
            "patches. May include pale tissue."
        ),
        recorded_date_section=(
            "Training-date one-hot indicators plus section 1/2. Unknown dates "
            "have all date indicators set to zero."
        ),
        penalty=100.0,
        training_mice=len(set(ids_train)),
        validation_mice=len(set(ids_val)),
        outcomes=results,
    )
    (report / "results.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False), encoding="utf-8"
    )
    with (report / "sections.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=detail[0])
        writer.writeheader()
        writer.writerows(detail)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument(
        "--out", type=Path, default=ROOT / "reports/impc_acquisition_controls"
    )
    arguments = p.parse_args()
    run(arguments.data, arguments.out)
