"""Single-image entry point for automatic mucosa, crypt and epithelial
injury analysis.
"""

import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image

from .glands import ROOT, WEIGHT_SHA256, gland_scores, load_gland_model
from .image_input import load_section
from .mucosa import load_mucosa_model, predict_mucosa
from .severity import image_injury
from .transfer import load_encoder


@lru_cache(maxsize=2)
def _models(weights):
    """Load and cache the configured crypt and mucosa models for a weight
    set.
    """
    config = json.loads((weights / "gland_settings.json").read_text())
    mucosa = load_mucosa_model(weights / "mucosa_model.json")
    if config.get("deployed_backend", "shan") == "independent":
        from .crypt_challenger import load_crypt_challenger_model

        gland = load_crypt_challenger_model(weights / "crypt_challenger.json")
    else:
        gland = load_gland_model(weights / "gland_unet.hdf5")
    return config, mucosa, gland


@lru_cache(maxsize=1)
def _transfer(weights):
    """Cache the image encoder used for relative injury estimation."""
    return load_encoder(weights / "mobilenet_v3_small_imagenet.h5")


def model_signature(weights):
    """Fingerprint the complete inference settings used in group statistics."""
    digest = hashlib.sha256(WEIGHT_SHA256.encode())
    for name in ("mucosa_model.json", "gland_settings.json", "injury.json"):
        digest.update((weights / name).read_bytes())
    if (
        json.loads((weights / "gland_settings.json").read_text()).get(
            "deployed_backend"
        )
        == "independent"
    ):
        digest.update((weights / "crypt_challenger.json").read_bytes())
    return digest.hexdigest()


def preview(rgb, mucosa, crypt, path):
    """Save the original image alongside a lightly shaded, physically
    aligned overlay.
    """
    h, w = rgb.shape[:2]
    ratio = min(1, 800 / w, 820 / h)
    size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    raw = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    overlay = raw.copy()
    mm = cv2.resize(
        mucosa.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
    )
    cc = cv2.resize(
        crypt.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
    )
    fg = cc.astype(bool)
    overlay[fg] = np.round(
        0.58 * overlay[fg] + 0.42 * np.array([247, 177, 37])
    ).astype(np.uint8)
    contours, _ = cv2.findContours(mm, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 108, 125), 2, cv2.LINE_AA)
    frame = np.full((size[1] + 40, 2 * size[0] + 12, 3), 255, np.uint8)
    frame[40:, : size[0]] = raw
    frame[40:, size[0] + 12 :] = overlay
    cv2.putText(
        frame,
        "H&E",
        (8, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.57,
        (44, 47, 48),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Mucosa outline / crypts in gold",
        (size[0] + 18, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        min(0.55, size[0] / 520),
        (44, 47, 48),
        1,
        cv2.LINE_AA,
    )
    Image.fromarray(frame).save(path)


def components(mask, mx, my, destination):
    """Count binary components; merged or cut components need not be whole
    crypts.
    """
    n, _, stats, centers = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    h, w = mask.shape
    with destination.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "component_id",
                "area_um2",
                "centroid_x_um",
                "centroid_y_um",
                "touches_image_edge",
            )
        )
        for i in range(1, n):
            x, y, bw, bh, area = map(int, stats[i])
            writer.writerow(
                (
                    i,
                    area * mx * my,
                    (centers[i, 0] + 0.5) * mx,
                    (centers[i, 1] + 0.5) * my,
                    x == 0 or y == 0 or x + bw == w or y + bh == h,
                )
            )
    return n - 1


def analyze(
    path,
    destination,
    *,
    mpp=None,
    fallback_mpp=None,
    weights=None,
    display_name=None,
):
    """Read one section, run the frozen models, and publish a verified
    result folder.
    """
    path = Path(path)
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Choose a new result directory.")
    weights = Path(weights or ROOT / "weights").resolve()
    section = load_section(path, mpp, fallback_mpp=fallback_mpp)
    rgb = section.rgb
    mx, my = section.mpp_x, section.mpp_y
    config, mucosa_model, glands = _models(weights)
    mucosa = predict_mucosa(rgb, math.sqrt(mx * my), mucosa_model)
    cutoff = int(config["threshold"])
    backend = config.get("deployed_backend", "shan")
    if np.any(mucosa):
        if backend == "independent":
            from .crypt_challenger import crypt_challenger_scores

            scores = crypt_challenger_scores(rgb, glands, math.sqrt(mx * my))
        else:
            scores = gland_scores(rgb, glands)
        crypt = (scores > cutoff) & mucosa
    else:
        crypt = np.zeros_like(mucosa, dtype=bool)
    mucosa_area = int(mucosa.sum()) * mx * my / 1e6
    crypt_area = int(crypt.sum()) * mx * my / 1e6
    warnings = []
    if max(section.source_mpp_x, section.source_mpp_y) > 1.0:
        warnings.append("coarse_source_resolution")
    if section.scale_source == "assumed_profile":
        warnings.append("assumed_scale")
    if not mucosa_area:
        warnings.append("no_detected_mucosa")
    if mucosa_area and not crypt_area:
        warnings.append("no_detected_crypts")
    if mucosa[[0, -1], :].any() or mucosa[:, [0, -1]].any():
        warnings.append("mucosa_on_image_edge")
    # Grade directly from H&E. A failed mucosal segmentation can occur in
    # severely damaged tissue and must not automatically censor its injury
    # score.
    try:
        injury = image_injury(
            rgb, mx, my, weights / "injury.json", lambda: _transfer(weights)
        )
    except ValueError as err:
        if "tissue" not in str(err).lower():
            raise
        injury = {
            "status": "insufficient_tissue",
            "band": None,
            "score_z": None,
        }
        warnings.append("insufficient_tissue_for_grade")
    official_grade = None
    if (weights / "impc_injury.json").is_file():
        from . import impc

        try:
            original = (
                impc.imread(path)
                if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
                else rgb
            )
            official_grade = impc.predict(
                original, weights / "impc_injury.json", _transfer(weights)
            )
        except ValueError as err:
            if "tissue" not in str(err).lower():
                raise
            official_grade = {
                "status": "insufficient_tissue",
                "grade": None,
                "score": None,
            }
    with path.open("rb") as f:
        source_hash = hashlib.file_digest(f, "sha256").hexdigest()
    res = {
        "input_name": display_name or path.name,
        "input_sha256": source_hash,
        "model_signature": model_signature(weights),
        "source_size_px": section.source_size,
        "source_mpp_x": section.source_mpp_x,
        "source_mpp_y": section.source_mpp_y,
        "scale_source": section.scale_source,
        "mask_size_px": [rgb.shape[1], rgb.shape[0]],
        "mask_mpp_x": mx,
        "mask_mpp_y": my,
        "measurement_status": "available"
        if mucosa_area
        else "no_detected_mucosa",
        "mucosa_area_mm2": mucosa_area,
        "crypt_area_mm2": crypt_area,
        "crypt_area_pct": 100 * crypt_area / mucosa_area
        if mucosa_area
        else None,
        "gland_backend": backend,
        "gland_threshold_u8_strict_gt": cutoff,
        "injury": injury,
        "qc_flags": warnings,
    }
    if official_grade is not None:
        res["impc_epithelial_injury"] = official_grade
        res["impc_model_sha256"] = hashlib.sha256(
            (weights / "impc_injury.json").read_bytes()
        ).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        for name, mask in (("mucosa_mask", mucosa), ("crypt_mask", crypt)):
            Image.fromarray(mask.astype(np.uint8) * 255).save(
                stage / f"{name}.png"
            )
        res["crypt_component_count"] = components(
            crypt, mx, my, stage / "crypt_components.csv"
        )
        preview(rgb, mucosa, crypt, stage / "overlay.png")
        (stage / "summary.json").write_text(
            json.dumps(res, indent=2, allow_nan=False), encoding="utf-8"
        )
        stage.rename(destination)
    return res


def main():
    """Run the frozen single-ring pipeline with the supplied image and
    scale.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--mpp",
        type=float,
        help="Verified µm per source pixel if metadata are missing.",
    )
    p.add_argument(
        "--assume-shan-scale",
        action="store_true",
        help="Use the 0.5 µm/px source profile only if metadata are absent.",
    )
    p.add_argument("--weights", type=Path, default=ROOT / "weights")
    a = p.parse_args()
    try:
        result = analyze(
            a.image,
            a.out,
            mpp=a.mpp,
            fallback_mpp=0.5 if a.assume_shan_scale else None,
            weights=a.weights,
        )
    except (OSError, ValueError, RuntimeError) as err:
        p.exit(2, f"Analysis stopped: {err}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
