"""Apply a fixed color cast to four manually outlined development rings."""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crypt_validation import cached_scores
from train_mucosa import samples

from colon_he.camera import bright_glass, scale_color
from colon_he.glands import ROOT, WEIGHT_SHA256, gland_scores, load_gland_model
from colon_he.mucosa import load_mucosa_model, predict_mucosa

CAMERA_NAME = "0a4b766de88cdb50e9a511431b5829d6_s1.jpg"
CAMERA_SHA256 = (
    "db7feee74f1100d3c04297c85b41e7567521af48f5626ad8238297dd46cd54d1"
)
CONDITIONS = ("original", "tinted", "white_balanced")
MEASURES = (
    "mucosa_dice",
    "gland_dice_manual_mucosa",
    "manual_crypt_percent",
    "automatic_crypt_percent",
    "fraction_error_pp",
    "absolute_fraction_error_pp",
)


def dice(a, b):
    """Return Dice overlap for two masks, including a pair of empty masks."""
    n = int(a.sum()) + int(b.sum())
    return 2 * np.count_nonzero(a & b) / n if n else 1.0


def read_image(path, mode):
    """Load a development image or mask in the requested color mode."""
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def measures(mucosa, score, source_mucosa, source_gland):
    """Compare predicted masks and crypt fractions with manual outlines."""
    gland = score > 127
    n_mucosa = int(mucosa.sum())
    ref = (
        100 * np.count_nonzero(source_gland) / np.count_nonzero(source_mucosa)
    )
    fraction = (
        100 * np.count_nonzero(gland & mucosa) / n_mucosa if n_mucosa else None
    )
    error = fraction - ref if fraction is not None else None
    return {
        "mucosa_dice": dice(mucosa, source_mucosa),
        "gland_dice_manual_mucosa": dice(gland & source_mucosa, source_gland),
        "manual_crypt_percent": ref,
        "automatic_crypt_percent": fraction,
        "fraction_error_pp": error,
        "absolute_fraction_error_pp": abs(error)
        if error is not None
        else None,
    }


def average(rows):
    """Average each available metric across the supplied paired sections."""
    result = {}
    for key in MEASURES:
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def write_csv(path, rows):
    """Export the color-stress measurements to a CSV with column names."""
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    """Compare paired native, color-cast, and corrected tissue images."""
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    cv2.setNumThreads(1)
    if args.camera.name != CAMERA_NAME:
        raise ValueError(
            f"The prespecified training camera image is {CAMERA_NAME}."
        )
    if hashlib.sha256(args.camera.read_bytes()).hexdigest() != CAMERA_SHA256:
        raise ValueError(
            (
                "Camera source checksum differs from the recorded "
                "illumination reference."
            )
        )
    camera_glass = bright_glass(read_image(args.camera, "RGB"))
    print(
        f"Source camera bright-glass RGB {camera_glass.tolist()}", flush=True
    )
    mucosa_model = load_mucosa_model()
    gland_model = load_gland_model()
    args.reports.mkdir(parents=True, exist_ok=True)
    rows = []
    for mouse, folder in samples(args.data, "val"):
        original = read_image(folder / "crop.png", "RGB")
        source_mucosa = read_image(folder / "mucosa_mask.png", "L") > 0
        source_gland = (
            read_image(folder / "gland_mask.png", "L") > 0
        ) & source_mucosa
        tinted = scale_color(original, camera_glass / 255)
        tinted_glass = bright_glass(tinted)
        if np.any(tinted_glass <= 0):
            raise ValueError(
                f"Could not estimate glass illumination in {folder.name}."
            )
        for condition in CONDITIONS:
            if condition == "original":
                image = original
                score = cached_scores(folder, args.cache, lambda: gland_model)
            else:
                image = (
                    tinted
                    if condition == "tinted"
                    else scale_color(tinted, 255 / tinted_glass)
                )
                score = gland_scores(image, gland_model)
            mucosa = predict_mucosa(image, 0.5, mucosa_model)
            row = dict(
                mouse_id=mouse,
                sample_id=folder.name,
                condition=condition,
                tinted_glass_r=tinted_glass[0],
                tinted_glass_g=tinted_glass[1],
                tinted_glass_b=tinted_glass[2],
                **measures(mucosa, score, source_mucosa, source_gland),
            )
            rows.append(row)
            print(
                f"{folder.name} {condition} mucosa {row['mucosa_dice']:.3f}, "
                f"glands {row['gland_dice_manual_mucosa']:.3f}",
                flush=True,
            )
            del score, mucosa, image
    write_csv(args.reports / "camera_color_sections.csv", rows)
    mouse_rows = []
    summaries = {}
    for condition in CONDITIONS:
        condition_rows = [r for r in rows if r["condition"] == condition]
        group = []
        for mouse in sorted({r["mouse_id"] for r in condition_rows}):
            sections = [r for r in condition_rows if r["mouse_id"] == mouse]
            available = sum(
                r["automatic_crypt_percent"] is not None for r in sections
            )
            group.append(
                dict(
                    condition=condition,
                    mouse_id=mouse,
                    n_sections=len(sections),
                    n_sections_with_fraction=available,
                    **average(sections),
                )
            )
        mouse_rows.extend(group)
        summaries[condition] = dict(
            n_mice_with_fraction=sum(
                r["automatic_crypt_percent"] is not None for r in group
            ),
            **average(group),
        )
    write_csv(args.reports / "camera_color_mice.csv", mouse_rows)
    manifest = json.loads(
        (ROOT / "weights" / "mucosa_model.json").read_text(encoding="utf-8")
    )
    report = {
        "camera_file": args.camera.name,
        "camera_sha256": CAMERA_SHA256,
        "camera_glass_rgb": camera_glass.tolist(),
        "gland_sha256": WEIGHT_SHA256,
        "mucosa_sha256": manifest["network_sha256"],
        "mouse_macro_measures": summaries,
    }
    (args.reports / "camera_color_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Top-level manual Shan case folder",
    )
    parser.add_argument(
        "--camera",
        type=Path,
        required=True,
        help="Prespecified IMPC training image",
    )
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    parser.add_argument("--threads", type=int, default=2)
    main(parser.parse_args())
