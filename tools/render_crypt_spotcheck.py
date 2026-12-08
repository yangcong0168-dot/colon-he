"""Render matched H&E and contour panels for the locked ten-section draw."""

import argparse
import json
from pathlib import Path
import random
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER = (250, 249, 246)
INK = (28, 48, 52)
ORANGE = (250, 151, 33)
TEAL = (13, 171, 174)
BOX = 448


def font(size, bold=False):
    """Find a readable font on Windows or Linux."""
    for family in (
        "C:/Windows/Fonts/segoeuib.ttf"
        if bold
        else "C:/Windows/Fonts/segoeui.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def choose_fields(photo, key):
    """Locate one dense field and one randomly drawn tissue field from H&E."""
    w, h = photo.size
    small_size = (max(1, w // 8), max(1, h // 8))
    small = np.asarray(
        photo.resize(small_size, Image.Resampling.BOX), dtype=np.float32
    )
    r, g, b = small.transpose(2, 0, 1)
    stain = (g < 225) & (np.maximum(r, b) - g > 8)
    strength = (255 - g) * np.maximum((r + b) / 2 - g, 0) / 255
    candidates = []
    side = BOX // 8
    for y in range(0, small_size[1] - side + 1, side // 2):
        for x in range(0, small_size[0] - side + 1, side // 2):
            region = np.s_[y : y + side, x : x + side]
            if stain[region].mean() >= 0.70:
                candidates.append(
                    (float(strength[region].mean()), x * 8, y * 8)
                )
    if not candidates:
        raise ValueError("No sufficiently stained audit field in this image.")
    _, dx, dy = max(candidates)
    others = [
        (x, y)
        for _, x, y in candidates
        if abs(x - dx) >= BOX or abs(y - dy) >= BOX
    ]
    if not others:
        raise ValueError("Two disjoint tissue fields could not be drawn.")
    rx, ry = random.Random(int(key[:16], 16)).choice(others)
    return [(x, y, x + BOX, y + BOX) for x, y in ((dx, dy), (rx, ry))]


def pair(photo, mucosa, crypt, box, size):
    """Render an exact spatial pair with region contours over the same RGB."""
    thumb = photo.crop(box).resize(size, Image.Resampling.LANCZOS)
    rgb = np.array(thumb)
    for mask, color in ((mucosa, TEAL), (crypt, ORANGE)):
        binary = np.asarray(
            mask.crop(box).resize(size, Image.Resampling.NEAREST)
        )
        paths, _ = cv2.findContours(
            binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(rgb, paths, -1, color, 1, cv2.LINE_AA)
    return thumb, Image.fromarray(rgb)


def fitted(size, bounds):
    """Fit a complete section inside its panel with its aspect ratio intact."""
    scale = min(a / b for a, b in zip(bounds, size))
    return tuple(max(1, round(n * scale)) for n in size)


def paste_centered(canvas, image, x, y, width, height):
    """Place a section without clipping its edges."""
    canvas.paste(
        image,
        (x + (width - image.width) // 2, y + (height - image.height) // 2),
    )


def mark_field(image, box, original_wh):
    """Identify the dense example field on the whole-section thumbnail."""
    copy = image.copy()
    sx, sy = copy.width / original_wh[0], copy.height / original_wh[1]
    x, y, right, bottom = box
    coords = [
        round(x * sx),
        round(y * sy),
        round(right * sx),
        round(bottom * sy),
    ]
    draw = ImageDraw.Draw(copy)
    draw.rectangle(coords, outline=(31, 38, 39), width=3)
    draw.rectangle(
        [coords[0] + 1, coords[1] + 1, coords[2] - 1, coords[3] - 1],
        outline=(255, 255, 255),
        width=1,
    )
    return copy


def case_panels(data, out, case):
    """Check measured areas and save the whole section and two details."""
    location = out / "sections" / case["sample"]
    summary = json.loads((location / "summary.json").read_bytes())
    if (
        summary["crypt_method"] != "dss-refined"
        or summary["input_sha256"] != case["sha256"]
    ):
        raise ValueError("Model or input differs from the locked draw.")
    with Image.open(data / case["image"]) as raw:
        photo = raw.convert("RGB")
    with Image.open(location / "mucosa_mask.png") as source:
        mucosa = source.convert("L")
    with Image.open(location / "crypt_mask.png") as source:
        crypt = source.convert("L")
    if photo.size != crypt.size or photo.size != mucosa.size:
        raise ValueError("The stored masks must align with the native H&E.")
    nm = mucosa.histogram()[255]
    nc = crypt.histogram()[255]
    expected = nc * summary["mask_mpp_x"] * summary["mask_mpp_y"] / 1e6
    if not np.isclose(expected, summary["crypt_area_mm2"]):
        raise ValueError(
            "The reported crypt area differs from the saved mask."
        )
    fields = choose_fields(photo, case["sha256"])
    extent = (0, 0, *photo.size)
    whole = pair(photo, mucosa, crypt, extent, fitted(photo.size, (460, 350)))
    details = [pair(photo, mucosa, crypt, box, (355, 355)) for box in fields]
    review = Image.new("RGB", (980, 1252), PAPER)
    dr = ImageDraw.Draw(review)
    dr.text(
        (20, 13),
        case["sample"] + "  |  " + case["group"],
        font=font(29, True),
        fill=INK,
    )
    dr.text((20, 56), "Native H&E", font=font(20, True), fill=INK)
    dr.text(
        (505, 56),
        "Crypts in gold     Mucosal boundary in teal",
        font=font(20, True),
        fill=INK,
    )
    for i, (title, pictures) in enumerate(
        zip(
            (
                "Whole cross-section",
                "Densely stained field",
                "Random tissue field",
            ),
            [whole, *details],
        )
    ):
        y = 88 + 383 * i
        dr.text((20, y), title, font=font(18), fill=INK)
        for j, picture in enumerate(pictures):
            if not i:
                picture = mark_field(picture, fields[0], photo.size)
            paste_centered(review, picture, 20 + j * 480, y + 25, 455, 350)
    dr.text(
        (20, 1230),
        "Each field is 224 µm wide and was selected from the H&E alone.",
        font=font(15),
        fill=INK,
    )
    review.save(location / "review.jpg", quality=91)
    overview = [mark_field(p, fields[0], photo.size) for p in whole]
    short = case["sample"].rsplit("-", 1)[-1]
    metric = dict(
        section=short,
        group=case["group"],
        mouse=case["mouse"],
        status=summary["measurement_status"],
        crypt_area_pct=summary["crypt_area_pct"],
        raw_crypt_area_pct=100 * nc / nm if nm else None,
        source_mouse_epithelial_z=case["mouse_epithelial_z"],
        predicted_impc_grade=summary.get("impc_epithelial_injury", {}).get(
            "grade"
        ),
        crypt_area_mm2=summary["crypt_area_mm2"],
        mucosa_area_mm2=summary["mucosa_area_mm2"],
        crypt_pixels=nc,
        mucosa_pixels=nm,
        flags=summary["qc_flags"],
        dense_and_random_boxes_xyxy=fields,
        model_signature=summary["model_signature"],
    )
    return metric, [*overview, *details[0]]


def render(data, out):
    """Create two contact sheets with every selected animal and QC status."""
    draw = json.loads((out / "draw.json").read_bytes())
    rows = []
    group_stats = {}
    for group, title in (
        ("DSS", "DSS, higher epithelial change"),
        ("naive", "Untreated controls"),
    ):
        panel_w, panel_h, row_h = 301, 210, 262
        canvas = Image.new("RGB", (1300, 1470), PAPER)
        dr = ImageDraw.Draw(canvas)
        dr.text(
            (22, 12),
            title + "  |  Five random sections",
            font=font(31, True),
            fill=INK,
        )
        dr.text(
            (22, 59),
            "One section per mouse. Gold outlines predicted crypts. "
            "Teal outlines predicted mucosa.",
            font=font(18),
            fill=INK,
        )
        for j, label in enumerate(
            (
                "Whole H&E",
                "Model contours",
                "Boxed H&E field",
                "Model contours on field",
            )
        ):
            dr.text((22 + j * 319, 99), label, font=font(20, True), fill=INK)
        for i, case in enumerate(
            c for c in draw["cases"] if c["group"] == group
        ):
            metric, images = case_panels(data, out, case)
            rows.append(metric)
            y = 139 + i * row_h
            pct = metric["crypt_area_pct"]
            reading = (
                f"{pct:.1f}% crypt area in mucosa"
                if pct is not None
                else "area estimate withheld by QC"
            )
            dr.text(
                (22, y),
                f"{metric['section']}    {reading}",
                font=font(18, True),
                fill=INK,
            )
            for j, img in enumerate(images):
                img = img.resize(
                    fitted(img.size, (panel_w, panel_h)),
                    Image.Resampling.LANCZOS,
                )
                paste_centered(
                    canvas, img, 22 + j * 319, y + 25, panel_w, panel_h
                )
        dr.text(
            (22, 1437),
            "Boxed fields are 224 µm wide and were chosen from the H&E. "
            "Images from Shan et al. (2021).",
            font=font(16),
            fill=INK,
        )
        canvas.save(out / (group + "_spotcheck.jpg"), quality=92)
        values = [
            r["crypt_area_pct"]
            for r in rows
            if r["group"] == group and r["crypt_area_pct"] is not None
        ]
        group_stats[group] = dict(
            n=5,
            available=len(values),
            median=median(values) if values else None,
            range_pct=[min(values), max(values)] if values else None,
        )
    if len({r["model_signature"] for r in rows}) != 1:
        raise ValueError("The ten sections have different model signatures.")
    result = dict(
        crypt_method="dss-refined",
        seed=draw["seed"],
        group_summary=group_stats,
        sections=rows,
    )
    (out / "spotcheck.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    render(opts.data, opts.out)
