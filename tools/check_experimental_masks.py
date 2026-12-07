"""Compare experimental segmentations with reserved Shan manual masks."""

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from camera_color_stress import dice, read_image, write_csv
from illumination_sensitivity import dim_image
from train_mucosa import samples

ROOT = Path(__file__).resolve().parents[1]


def main(data, out, cache):
    """Measure mask agreement on reserved native and color-cast sections."""
    if out.exists():
        raise ValueError("Choose a fresh report folder.")
    out.mkdir(parents=True)
    cache.mkdir(parents=True, exist_ok=False)
    rows = []
    for mouse, folder in samples(data, "test"):
        gold_mu = read_image(folder / "mucosa_mask.png", "L") > 0
        gold_cr = (read_image(folder / "gland_mask.png", "L") > 0) & gold_mu
        gold_pct = 100 * np.count_nonzero(gold_cr) / np.count_nonzero(gold_mu)
        for profile in ("native", "dim_green"):
            case = cache / (folder.name + "_" + profile)
            case.mkdir()
            image = folder / "crop.png"
            if profile == "dim_green":
                image = case / "dim_green.png"
                altered = dim_image(
                    read_image(folder / "crop.png", "RGB"), profile
                )
                Image.fromarray(altered).save(image, compress_level=1)
            output = case / "results"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/experimental_crypt.py"),
                    str(image),
                    "--out",
                    str(output),
                    "--mpp",
                    "0.5",
                ],
                check=True,
                cwd=ROOT,
            )
            packed = read_image(output / "experimental_mask.png", "L")
            if packed.shape != gold_mu.shape or not set(
                np.unique(packed)
            ).issubset({0, 128, 255}):
                raise ValueError(
                    (
                        "Model output and reference masks are not on the "
                        "same grid."
                    )
                )
            annotation = json.loads(
                (output / "experimental_result.json").read_text(
                    encoding="utf-8"
                )
            )
            measured = annotation["measurement"]
            raw = measured["raw_fraction"]
            allowed = measured["research_fraction_after_qc"] is not None
            estimated_cr = packed == 255
            estimated_mu = packed > 0
            if raw is not None:
                np.testing.assert_allclose(
                    raw,
                    np.count_nonzero(estimated_cr)
                    / np.count_nonzero(estimated_mu),
                )
            row = dict(
                mouse_id=mouse,
                sample_id=folder.name,
                profile=profile,
                post_qc_available=allowed,
                review_reasons="|".join(measured["review_reasons"]),
                mucosa_dice=dice(estimated_mu, gold_mu),
                end_to_end_crypt_dice=dice(estimated_cr, gold_cr),
                reference_pct=gold_pct,
                raw_pct=None if raw is None else 100 * raw,
                absolute_error_pp=None
                if raw is None
                else abs(100 * raw - gold_pct),
            )
            rows.append(row)
            print(
                folder.name,
                profile,
                round(row["end_to_end_crypt_dice"], 3),
                flush=True,
            )
    write_csv(out / "sections.csv", rows)
    outcome = {}
    for profile in ("native", "dim_green"):
        selected = [row for row in rows if row["profile"] == profile]
        group = {
            "sections": len(selected),
            "n_released": sum(r["post_qc_available"] for r in selected),
            "n_mice": len({r["mouse_id"] for r in selected}),
        }
        for key in (
            "mucosa_dice",
            "end_to_end_crypt_dice",
            "absolute_error_pp",
        ):
            by_mouse = defaultdict(list)
            for row in selected:
                if row[key] is not None:
                    by_mouse[row["mouse_id"]].append(row[key])
            group[key] = (
                mean(mean(values) for values in by_mouse.values())
                if by_mouse
                else None
            )
        outcome[profile] = group
    (out / "results.json").write_text(
        json.dumps(outcome, indent=2, allow_nan=False), encoding="utf-8"
    )
    lines = [
        (
            "# Experimental single-image crypt segmentation against "
            "manual outlines"
        ),
        "",
        (
            "We prespecified the two held-out mice in the original split "
            "and included all three sections with pixel annotations. We "
            "uploaded each image twice at 0.5 µm/px, once in its native "
            "colors and once under a fixed multiplicative green cast "
            "(RGB white point 178, 200, 172). The experimental workflow "
            "estimated the glass white point, mucosa and crypts. We "
            "compared its aligned masks to manual crypt and mucosal "
            "outlines. This supplementary check followed the "
            "rank-association study in 20 IMPC mice. Parameters were "
            "unchanged after viewing the results."
        ),
        "",
        (
            "| Condition | Images passing checks | Mucosa Dice | "
            "End-to-end crypt Dice | Crypt fraction MAE (percentage "
            "points) |"
        ),
        "|---|---:|---:|---:|---:|",
    ]
    for profile, label in (
        ("native", "Native color"),
        ("dim_green", "Simulated dim green illumination"),
    ):
        vals = outcome[profile]
        error = (
            "Unavailable"
            if vals["absolute_error_pp"] is None
            else f"{vals['absolute_error_pp']:.2f}"
        )
        lines.append(
            (
                f"| {label} | {vals['n_released']}/{vals['sections']} | "
                f"{vals['mucosa_dice']:.3f} | "
                f"{vals['end_to_end_crypt_dice']:.3f} | {error} |"
            )
        )
    lines += [
        "",
        (
            "Dice includes the raw masks for every upload. Area error "
            "includes every audited reading with an available raw "
            "denominator, averaged within mouse and then across mice. Of "
            "735 eligible manual outlines on the three images, 733 were "
            "labeled normal. Both illumination conditions use the same "
            "tissue. This check estimates pixel overlap in these "
            "sections. Accuracy on damaged crypts in other laboratories "
            "remains unknown."
        ),
        "",
        (
            "[Section-level measurements](sections.csv) · "
            "[Machine-readable results](results.json) · [Independent "
            "camera-image study](../crypt_replication/README.md)"
        ),
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=ROOT.parent / "colon_data/shan/manual"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "reports/experimental_mask_agreement",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=ROOT / ".cache/experimental-mask-agreement",
    )
    args = parser.parse_args()
    main(args.data, args.out, args.cache)
