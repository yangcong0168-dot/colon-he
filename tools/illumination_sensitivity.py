"""Measure segmentation sensitivity to microscope illumination and make an
exploratory overlay.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colon_he import camera, pipeline
from colon_he.glands import ROOT, gland_scores, load_gland_model
from colon_he.image_input import load_section
from colon_he.mucosa import load_mucosa_model, predict_mucosa
from camera_color_stress import average, measures, read_image
from train_mucosa import samples


def dim_image(rgb, kind):
    """Apply the specified exposure, glass tint, and optional radial
    vignette.
    """
    white = (190, 190, 190) if kind == "dim_neutral" else (178, 200, 172)
    out = camera.scale_color(rgb, np.asarray(white) / 255)
    if kind == "green_vignette":
        h, w = rgb.shape[:2]
        x2 = np.linspace(-1, 1, w, dtype=np.float32) ** 2
        for start in range(0, h, 128):
            end = min(start + 128, h)
            y2 = (
                (2 * np.arange(start, end, dtype=np.float32) / (h - 1) - 1)
                ** 2
            )[:, None]
            field = 1 - 0.1 * (y2 + x2)
            out[start:end] = np.rint(
                out[start:end] * field[:, :, None]
            ).astype(np.uint8)
    return out


def options(rgb, policy):
    """Return release and alternate white-balanced views with glass
    evidence.
    """
    normal, info = camera.prepare_segmentation_rgb(rgb, policy)
    glass = np.asarray(info["bright_glass_rgb"], dtype=np.float32)
    eligible = (
        info["decision"] == "unchanged"
        and info["glass_fraction"] >= 0.05
        and glass.min() >= 100
        and glass.max() <= 235
    )
    corrected = camera.scale_color(rgb, 255 / glass) if eligible else normal
    return normal, corrected, info, bool(eligible)


def masks(rgb, mx, my, models):
    """Predict mucosa, crypt probabilities, and thresholded mucosal crypts."""
    config, mucosa_net, crypt_net = models
    mucosa = predict_mucosa(rgb, math.sqrt(mx * my), mucosa_net)
    score = gland_scores(rgb, crypt_net)
    return mucosa, score, (score > int(config["threshold"])) & mucosa


def validate(data, out, models, policy):
    """Compare both corrections with manual masks under each illumination."""
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for mouse, folder in samples(data, "val"):
        original = read_image(folder / "crop.png", "RGB")
        manual_mu = read_image(folder / "mucosa_mask.png", "L") > 0
        manual_cr = (
            read_image(folder / "gland_mask.png", "L") > 0
        ) & manual_mu
        for condition in ("dim_neutral", "dim_green", "green_vignette"):
            raw, corrected, _, eligible = options(
                dim_image(original, condition), policy
            )
            for name, rgb in (("release", raw), ("alternate", corrected)):
                mu, score, _ = masks(rgb, 0.5, 0.5, models)
                row = dict(
                    mouse_id=mouse,
                    section=folder.name,
                    condition=condition,
                    arm=name,
                    correction_eligible=eligible,
                    **measures(mu, score, manual_mu, manual_cr),
                )
                rows.append(row)
                print(
                    folder.name,
                    condition,
                    name,
                    round(row["mucosa_dice"], 3),
                    flush=True,
                )
        with (out / "sections.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    grouped = []
    for condition in sorted({r["condition"] for r in rows}):
        for arm in ("release", "alternate"):
            group = [
                r
                for r in rows
                if r["condition"] == condition and r["arm"] == arm
            ]
            by_mouse = [
                average([r for r in group if r["mouse_id"] == mouse])
                for mouse in sorted({r["mouse_id"] for r in group})
            ]
            grouped.append(
                dict(
                    condition=condition,
                    arm=arm,
                    n_mice=len(by_mouse),
                    n_sections=len(group),
                    n_eligible=sum(r["correction_eligible"] for r in group),
                    **average(by_mouse),
                )
            )
    (out / "summary.json").write_text(
        json.dumps(grouped, indent=2, allow_nan=False), encoding="utf-8"
    )


def example(source, out, mpp, models, policy):
    """Save the calibrated example overlays and white-point eligibility
    audit.
    """
    section = load_section(source, mpp)
    _, adapted, info, eligible = options(section.rgb, policy)
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(
        source=source.name,
        use=(
            "exploratory alternate overlay, excluded from experiment "
            "statistics"
        ),
        dim_glass_eligible=eligible,
        estimated_glass_rgb=info["bright_glass_rgb"],
        glass_fraction=info["glass_fraction"],
    )
    if eligible:
        mu, _, cr = masks(adapted, section.mpp_x, section.mpp_y, models)
        summary["alternate_mucosa_frame_pct"] = float(100 * mu.mean())
        summary["alternate_crypt_pct_of_mucosa"] = (
            float(100 * cr.sum() / mu.sum()) if mu.any() else None
        )
        pipeline.preview(section.rgb, mu, cr, out / "alternate_overlay.png")
        for name, mask in (("alternate_mucosa", mu), ("alternate_crypt", cr)):
            Image.fromarray(mask.astype(np.uint8) * 255).save(
                out / f"{name}.png"
            )
    (out / "exploratory.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "example"))
    parser.add_argument(
        "source",
        type=Path,
        help=(
            "Shan manual directory for validate, or a single photo for example"
        ),
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--mpp", type=float)
    a = parser.parse_args()
    cv2.setNumThreads(1)
    weights = ROOT / "weights"
    model_set = (
        json.loads((weights / "gland_settings.json").read_text()),
        load_mucosa_model(weights / "mucosa_model.json"),
        load_gland_model(weights / "gland_unet.hdf5"),
    )
    photometry = camera.load_camera_policy(weights)
    if a.mode == "validate":
        validate(a.source, a.output, model_set, photometry)
    else:
        example(a.source, a.output, a.mpp, model_set, photometry)
