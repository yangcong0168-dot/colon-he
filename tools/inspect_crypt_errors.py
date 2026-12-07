"""Show tissue, expert crypt outlines and missed/extra regions on a real
annotated ring.
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image


def read(path, mode):
    """Decode the source image into the requested Pillow color mode."""
    with Image.open(path) as image:
        return np.asarray(image.convert(mode))


def outline(image, binary, color):
    """Draw the external mask contours on a copy of the tissue image."""
    out = image.copy()
    contours, _ = cv2.findContours(
        binary.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(out, contours, -1, color, 2, cv2.LINE_AA)
    return out


def draw(manual, prediction, destination):
    """Compare reference outlines with missed and extra crypt predictions."""
    rgb = read(manual / "crop.png", "RGB")
    mu = read(manual / "mucosa_mask.png", "L") > 127
    ref = (read(manual / "gland_mask.png", "L") > 127) & mu
    pred = read(prediction / "crypt_mask.png", "L") > 127
    meta = json.loads(
        (prediction / "summary.json").read_text(encoding="utf-8")
    )
    if not (mu.shape == ref.shape == pred.shape == rgb.shape[:2]):
        raise ValueError(
            (
                "Manual, source and predicted masks must be aligned pixel for "
                "pixel."
            )
        )
    edge = round(256 / meta["mask_mpp_x"])
    step = edge // 2
    tiles = []
    h, w = mu.shape
    for y in range(0, h - edge + 1, step):
        for x in range(0, w - edge + 1, step):
            sl = np.s_[y : y + edge, x : x + edge]
            if mu[sl].mean() >= 0.45 and ref[sl].mean() >= 0.12:
                mismatch = np.count_nonzero(pred[sl] != ref[sl])
                missed = np.count_nonzero(ref[sl] & ~pred[sl])
                tiles.append((mismatch, missed, y, x))
    if not tiles:
        raise ValueError("No qualifying crypt-rich tiles.")
    failure = max(tiles, key=lambda v: (v[1], v[0], -v[2], -v[3]))
    other = [
        t
        for t in tiles
        if abs(t[2] - failure[2]) >= edge or abs(t[3] - failure[3]) >= edge
    ]
    ranked = sorted(other or tiles)
    typical = ranked[len(ranked) // 2]
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 7.4), layout="constrained")
    colors = np.array([[16, 132, 119], [183, 52, 111], [232, 143, 27]])
    titles = (
        "Original H&E",
        "Expert crypt outlines",
        "Prediction compared with expert",
    )
    data = []
    for i, (descriptor, tile) in enumerate(
        (("Median-error tile", typical), ("Largest missed area", failure))
    ):
        _, _, y, x = tile
        sl = np.s_[y : y + edge, x : x + edge]
        image, a, b = rgb[sl], ref[sl], pred[sl]
        overlay = image.copy()
        for mask, color in zip((a & b, a & ~b, ~a & b), colors):
            overlay[mask] = np.rint(0.48 * image[mask] + 0.52 * color).astype(
                np.uint8
            )
        panels = (image, outline(image, a, (21, 94, 125)), overlay)
        for j, (axis, panel) in enumerate(zip(axes[i], panels)):
            axis.imshow(panel)
            axis.set_xticks([])
            axis.set_yticks([])
            if i == 0:
                axis.set_title(titles[j], fontsize=11)
            if j == 0:
                axis.set_ylabel(descriptor, fontsize=11)
            for spine in axis.spines.values():
                spine.set_visible(False)
        width = 50 / meta["mask_mpp_x"]
        axes[i, 0].plot(
            [20, 20 + width], [edge - 23, edge - 23], c="black", lw=3
        )
        axes[i, 0].text(
            20,
            edge - 33,
            "50 µm",
            fontsize=8,
            color="black",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5),
        )
        data.append(
            dict(
                display=descriptor,
                x_px=x,
                y_px=y,
                edge_px=edge,
                crypt_reference_pixels=int(a.sum()),
                missed_pixels=int(np.count_nonzero(a & ~b)),
                extra_pixels=int(np.count_nonzero(~a & b)),
            )
        )
    fig.suptitle(
        f"Crypt segmentation detail  ·  {manual.name}",
        fontsize=15,
        weight="bold",
    )
    labels = ("Overlap", "Missed expert pixels", "Extra predicted pixels")
    fig.legend(
        [Patch(color=c / 255) for c in colors],
        labels,
        loc="outside lower center",
        ncols=3,
        frameon=False,
        fontsize=10,
    )
    destination.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination / "crypt_error_detail.png", dpi=175)
    plt.close(fig)
    (destination / "detail_selection.json").write_text(
        json.dumps(
            {
                ("selection"): (
                    "Largest missed-area 256 µm tile and median "
                    "pixel-disagreement tile among nonoverlapping "
                    "alternatives when available. Eligibility: at least 45% "
                    "manual mucosa and 12% expert crypt. Candidate grid has "
                    "half-tile stride."
                ),
                "image": manual.name,
                "eligible_tiles": len(tiles),
                "tiles": data,
                ("source"): (
                    "Shan et al., doi:10.1371/journal.pone.0252429; OSF s93hw"
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manual", "prediction", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    draw(args.manual, args.prediction, args.output)
