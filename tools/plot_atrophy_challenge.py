"""Create a local calibrated figure from the frozen leave-one-mouse-out
challenge.
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
from atrophy_challenge import ROOT, checked_manifest
from colon_he.crypt_challenger import (
    crypt_challenger_scores,
    load_crypt_challenger_model,
)
from fetch_impc_histology import read_csv
from self_train_crypts import digest
from train_crypt_challenger import raw_section

SIDE, MPP, PANEL = 256, 0.5, 368
BLUE, ORANGE = (0, 94, 151), (206, 88, 0)
X = (38, 426, 814)


def select_examples(rows):
    """Select prespecified missed and detected atrophic crypts by mouse."""
    eligible = sorted(
        (
            r
            for r in rows
            if r["model"] == "heldout_mouse_unet"
            and r["original_attribute"] == "atropic_severe"
        ),
        key=lambda r: (r["sample_id"], int(r["polygon_id"])),
    )
    selected = []
    for mouse, missed in (("002", True), ("002", False), ("005", False)):
        found = next(
            (
                r
                for r in eligible
                if r["mouse_id"] == mouse
                and (
                    int(r["overlapping_prediction_pixels"]) == 0
                    if missed
                    else 5 * int(r["overlapping_prediction_pixels"])
                    >= 4 * int(r["reference_pixels"])
                )
            ),
            None,
        )
        if found is None:
            raise ValueError(
                (
                    "No eligible severe-atrophy polygon for the prespecified "
                    "display rule."
                )
            )
        selected.append(found)
    return selected


def crop_and_verify(rgb, reference, pred, points, row):
    """Crop a registered crypt region and verify its audited pixel counts."""
    h, w = reference.shape
    low, high = points.min(axis=0), points.max(axis=0)
    left, top = np.clip(
        (low + high + 1 - SIDE) // 2, (0, 0), (w - SIDE, h - SIDE)
    )
    if np.any(low < (left, top)) or np.any(high >= (left + SIDE, top + SIDE)):
        raise ValueError(
            "A selected manual polygon does not fit in the fixed 128 µm field."
        )
    region = np.s_[top : top + SIDE, left : left + SIDE]
    painted = np.zeros((SIDE, SIDE), np.uint8)
    cv2.fillPoly(painted, [points - np.array([left, top], np.int32)], 1)
    target = painted.astype(bool) & reference[region]
    forecast = pred[region]
    counts = (int(target.sum()), int((target & forecast).sum()))
    expected = (
        int(row["reference_pixels"]),
        int(row["overlapping_prediction_pixels"]),
    )
    if counts != expected:
        raise ValueError(
            (
                f"Native registered mask counts {counts} differ from audited "
                f"counts {expected}."
            )
        )
    return rgb[region].copy(), target, forecast, (int(left), int(top))


def mask_overlay(rgb, mask, color, alpha):
    """Blend a mask onto the RGB crop and outline its boundary."""
    out = rgb.copy()
    out[mask] = np.rint(
        (1 - alpha) * out[mask] + alpha * np.asarray(color)
    ).astype(np.uint8)
    shapes, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    cv2.drawContours(out, shapes, -1, color, 1, cv2.LINE_AA)
    return out


def dashed_target(rgb, target):
    """Draw the reference polygon boundary using alternating line segments."""
    out = rgb.copy()
    shapes, _ = cv2.findContours(
        target.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    for path in shapes:
        points = path.reshape(-1, 2)
        if len(points) < 3:
            continue
        cycle = np.vstack([points, points[:1]])
        for i in range(0, len(points), 9):
            part = cycle[i : i + 6]
            if len(part) >= 2:
                cv2.polylines(
                    out, [part], False, (250, 250, 250), 3, cv2.LINE_AA
                )
                cv2.polylines(out, [part], False, BLUE, 1, cv2.LINE_AA)
    return out


def getfont(size, bold=False):
    """Load a suitable figure font, falling back to Pillow's default."""
    candidates = [
        Path("C:/Windows/Fonts") / ("arialbd.ttf" if bold else "arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu")
        / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental")
        / ("Arial Bold.ttf" if bold else "Arial.ttf"),
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return ImageFont.load_default(size=size)
    return ImageFont.truetype(str(path), size)


def render(examples):
    """Draw calibrated comparison panels and collect their native-pixel
    audit.
    """
    width, row_h = 1220, 458
    canvas = Image.new("RGB", (width, 208 + 3 * row_h + 70), "white")
    draw = ImageDraw.Draw(canvas)
    ink = (25, 41, 51)
    muted = (66, 83, 90)
    draw.text(
        (38, 20),
        "Severely atrophic crypts: manual outlines and model predictions",
        font=getfont(36, True),
        fill=ink,
    )
    draw.text(
        (38, 77),
        (
            "Each row shows one expert-labeled severely atrophic crypt. All "
            "three columns show the same 128 × 128 µm field."
        ),
        font=getfont(23),
        fill=muted,
    )
    draw.line((40, 139, 74, 139), fill=BLUE, width=5)
    draw.text((83, 122), "Manual target", font=getfont(22), fill=ink)
    draw.line((255, 139, 289, 139), fill=ORANGE, width=5)
    draw.text((299, 122), "All predicted crypts", font=getfont(22), fill=ink)
    for xx in range(625, 672, 13):
        draw.line((xx, 139, xx + 7, 139), fill=BLUE, width=3)
    draw.text(
        (683, 122),
        "Manual target on the prediction",
        font=getfont(22),
        fill=ink,
    )
    for x, title in zip(
        X,
        (
            "Original H&E",
            "Manually outlined target",
            "Held-out mouse prediction",
        ),
    ):
        draw.text((x, 168), title, font=getfont(23, True), fill=ink)
    raw_checks = []
    for i, (r, rgb, target, forecast, _) in enumerate(examples):
        y = 208 + i * row_h
        manual_n = int(r["reference_pixels"])
        overlap = int(r["overlapping_prediction_pixels"])
        section = r["sample_id"].rsplit("_", 1)[1]
        draw.text(
            (38, y),
            (
                f"Mouse {r['mouse_id']}  ·  section {section}  ·  outline "
                f"{r['polygon_id']}"
            ),
            font=getfont(24, True),
            fill=ink,
        )
        text = (
            f"Target covered: {overlap:,} / {manual_n:,} pixels  ("
            f"{100 * overlap / manual_n:.1f}%)"
        )
        draw.text(
            (1182, y + 2), text, font=getfont(22, True), fill=ink, anchor="ra"
        )
        panel_y = y + 39
        images = (
            rgb,
            mask_overlay(rgb, target, BLUE, 0.30),
            dashed_target(mask_overlay(rgb, forecast, ORANGE, 0.40), target),
        )
        for col, ar in enumerate(images):
            tile = Image.fromarray(ar).resize(
                (PANEL, PANEL), Image.Resampling.LANCZOS
            )
            canvas.paste(tile, (X[col], panel_y))
            if col == 0:
                raw_checks.append((X[col], panel_y, tile.tobytes()))
        baseline = panel_y + PANEL + 17
        span = round(25 / MPP * PANEL / SIDE)
        draw.line((X[0], baseline, X[0] + span, baseline), fill=ink, width=4)
        for endpoint in (X[0], X[0] + span):
            draw.line(
                (endpoint, baseline - 4, endpoint, baseline + 4),
                fill=ink,
                width=3,
            )
        draw.text(
            (X[0] + span + 12, baseline),
            "25 µm",
            font=getfont(19),
            fill=muted,
            anchor="lm",
        )
        draw.line(
            (38, y + row_h - 5, 1182, y + row_h - 5),
            fill=(218, 225, 229),
            width=1,
        )
    footer = 208 + 3 * row_h + 5
    draw.text(
        (38, footer),
        (
            "Evaluation used manual mucosa. Images were selected by "
            "prespecified criteria from 149 atrophic crypts."
        ),
        font=getfont(20),
        fill=muted,
    )
    draw.text(
        (38, footer + 31),
        (
            "Tissue images and annotations: Shan et al., PLOS ONE (2021)  ·  "
            "doi.org/10.1371/journal.pone.0252429"
        ),
        font=getfont(18),
        fill=muted,
    )
    return canvas, raw_checks


def run(a):
    """Create a new figure and verify its embedded audit after saving."""
    if a.output.exists():
        raise FileExistsError(a.output)
    cv2.setNumThreads(1)
    protocol, manifest = checked_manifest(a)
    freeze = json.loads((a.out / "freeze.json").read_text(encoding="utf8"))
    if digest(a.out / "protocol.json") != freeze["protocol_sha256"]:
        raise ValueError("Original challenge protocol differs.")
    selected = select_examples(read_csv(a.out / "polygons.csv"))
    records = {r["sample_id"]: r for r in manifest}
    examples = []
    nets = {}
    for r in selected:
        m = r["mouse_id"]
        case = records[r["sample_id"]]
        if (
            case["mouse"] != m
            or r["sample_id"]
            not in protocol["folds"][m]["evaluation_sections"]
        ):
            raise ValueError("Display requires out-of-mouse inference.")
        if m not in nets:
            path = a.weights / f"hold_{m}.npz"
            if digest(path) != freeze["both_model_sha256"][m]:
                raise ValueError(
                    "Evaluation weights differ from the sealed pair."
                )
            nets[m] = load_crypt_challenger_model(path.with_suffix(".json"))
        for key in ("image", "gland_annotation", "gland_mask", "mucosa_mask"):
            if digest(a.data / case[key]) != case[f"{key}_sha256"]:
                raise ValueError("Source panel differs.")
        rgb, ref, mucosa = raw_section((a.data / case["image"]).parent)
        pred = (crypt_challenger_scores(rgb, nets[m], MPP) > 127) & mucosa
        ann = json.loads(
            (a.data / case["gland_annotation"]).read_text(encoding="utf8")
        )[r["polygon_id"]]
        if ann["attr"] != "atropic_severe":
            raise ValueError("Unexpected reference attribute.")
        examples.append(
            (
                r,
                *crop_and_verify(
                    rgb,
                    ref & mucosa,
                    pred,
                    np.array(ann["coors"], np.int32),
                    r,
                ),
            )
        )
    figure, checks = render(examples)
    meta = PngImagePlugin.PngInfo()
    meta.add_text(
        "Source",
        "Shan et al. PLOS ONE (2021), "
        "https://doi.org/10.1371/journal.pone.0252429",
    )
    meta.add_text(
        "Selection",
        (
            "First severe polygon per group, sorted by section ID then "
            "numeric polygon ID: 002 zero, 002 >=80%, 005 >=80%. Three "
            "selected illustrations."
        ),
    )
    detail = [
        {
            "mouse_id": r["mouse_id"],
            "sample_id": r["sample_id"],
            "polygon_id": r["polygon_id"],
            "native_x": xy[0],
            "native_y": xy[1],
            "native_width": SIDE,
            "mpp": MPP,
            "native_source_sha256": records[r["sample_id"]]["image_sha256"],
            "reference_pixels": int(r["reference_pixels"]),
            "overlapping_prediction_pixels": int(
                r["overlapping_prediction_pixels"]
            ),
            "heldout_model_sha256": freeze["both_model_sha256"][r["mouse_id"]],
        }
        for r, _, _, _, xy in examples
    ]
    meta.add_text("NativeAudit", json.dumps(detail))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("xb") as stream:
        figure.save(stream, format="PNG", pnginfo=meta)
    with Image.open(a.output) as saved:
        if json.loads(saved.info["NativeAudit"]) != detail:
            raise ValueError("Native panel audit metadata is missing.")
        for x, y, pixels in checks:
            if saved.crop((x, y, x + PANEL, y + PANEL)).tobytes() != pixels:
                raise ValueError(
                    (
                        "Rendered H&E pixels do not match the corresponding "
                        "source crop."
                    )
                )
    print(json.dumps(detail), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument(
        "--data", type=Path, default=ROOT.parent / "colon_data/shan"
    )
    cli.add_argument(
        "--out", type=Path, default=ROOT / "reports/atrophy_challenge"
    )
    cli.add_argument(
        "--weights", type=Path, default=ROOT / "weights/research/atrophy_loo"
    )
    run(cli.parse_args())
