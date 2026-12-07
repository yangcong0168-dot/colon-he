"""Generate the study performance figure from the actual held-out
predictions.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    """Read the publication's held-out measurements from a CSV file."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compose(root):
    """Plot held-out grade and segmentation results from the source tables."""
    held = read(root / "impc_test_sections.csv")
    y = np.array([float(r["reference"]) for r in held])
    pred = np.array([float(r["prediction"]) for r in held])
    stats = json.loads((root / "impc_test.json").read_text())["selected"]
    cov = read(root / "coverage_test.csv")
    weak = read(root / "grade_test_mice.csv")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(10.3, 8.1), constrained_layout=True
    )
    ax = axes[0, 0]
    ax.plot([0, 3], [0, 3], "--", color="#77827e", linewidth=1)
    ax.scatter(
        y, pred, c="#176b70", s=16, alpha=0.36, linewidths=0, rasterized=True
    )
    ax.set(
        xlim=(-0.14, 3.14),
        ylim=(-0.14, 3.14),
        xticks=range(4),
        yticks=range(4),
        xlabel="Recorded epithelial score",
        ylabel="Single-image estimate",
    )
    ax.set_title(
        f"A   IMPC epithelial injury · {stats['n_mice']} mice", loc="left"
    )
    ax.text(
        0.04,
        0.94,
        f"Mouse-weighted MAE {stats['single_section_mouse_macro_mae']:.2f}",
        transform=ax.transAxes,
        va="top",
    )
    ax = axes[0, 1]
    mat = np.asarray(stats["confusion_image_counts_true_rows"])
    ax.imshow(mat, cmap="Blues", vmin=0, aspect="auto")
    for i, j in np.ndindex(mat.shape):
        ax.text(
            j,
            i,
            str(mat[i, j]),
            ha="center",
            va="center",
            color="white" if mat[i, j] > 0.55 * mat.max() else "#143956",
        )
    ax.set(
        xticks=range(4),
        yticks=range(4),
        xlabel="Estimated rounded grade",
        ylabel="Recorded rounded grade",
    )
    ax.set_title(
        f"B   IMPC exact-grade counts · {len(held)} sections", loc="left"
    )
    ax = axes[1, 0]
    names = [r["sample_id"].rsplit("-", 1)[-1] for r in cov]
    v = np.array(
        [[float(r["reference_pct"]), float(r["predicted_pct"])] for r in cov]
    )
    for i, vs in enumerate(v):
        ax.plot(vs, [i, i], color="#a4aaa7", zorder=0)
    ax.scatter(
        v[:, 0],
        range(len(v)),
        label="Manual masks",
        facecolors="white",
        edgecolors="#403b32",
        s=53,
        linewidths=1.5,
    )
    ax.scatter(
        v[:, 1], range(len(v)), label="Automatic masks", color="#bc7b2e", s=32
    )
    ax.set(
        yticks=range(len(v)),
        yticklabels=names,
        xlabel="Crypt area as % of mucosa",
        ylabel="Mouse and section",
        ylim=(-0.55, len(v) - 0.4),
    )
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set_title("C   Shan end-to-end crypt coverage · 2 mice", loc="left")
    ax = axes[1, 1]
    w = np.array(
        [
            [float(r["reference_z"]), float(r["prediction_mean_z"])]
            for r in weak
        ]
    )
    ax.plot([-1.5, 2], [-1.5, 2], "--", color="#77827e", linewidth=1)
    ax.scatter(w[:, 0], w[:, 1], color="#584477", s=40, zorder=2)
    offsets = {
        "075": (6, -16),
        "079": (6, 3),
        "083": (6, 6),
        "010": (-27, 4),
        "017": (5, 5),
    }
    for r, (a, b) in zip(weak, w):
        mouse = r["mouse_id"][-3:]
        ax.annotate(
            mouse,
            (a, b),
            xytext=offsets.get(mouse, (4, 4)),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set(
        xlabel="Digitized mouse-level reference (z)",
        ylabel="Mean across that mouse’s image estimates (z)",
        xlim=(-1.5, 2),
        ylim=(-1.5, 2),
    )
    ax.set_title(
        "D   Shan mouse-average epithelial change · 5 mice", loc="left"
    )
    for ax in (axes[0, 0], axes[1, 0], axes[1, 1]):
        ax.grid(True, color="#e8eae7", zorder=0, linewidth=0.7)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Held-out performance on mouse colon H&E",
        fontsize=16,
        fontweight="semibold",
        x=0.03,
        ha="left",
    )
    fig.savefig(root / "performance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reports",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports",
    )
    a = p.parse_args()
    compose(a.reports)
