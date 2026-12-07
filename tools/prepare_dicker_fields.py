"""Recover selected CD3-independent mouse colon H&E fields in Dicker et al.
(2022).

Use an environment with Pillow and pypdf. The source PDF is CC BY. The
image positions and ordinal values below refer only to the original PDF
checksum.
"""

import argparse
import csv
import hashlib
import math
from pathlib import Path
import urllib.request

from PIL import ImageDraw
from pypdf import PdfReader


SOURCE = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC9652117.1/PMC9652117.1.pdf"
)
SHA256 = "8d69fef3f4c67ffb099fbfe41a8e13863297aa73051a58387c3caf5ae0f44e0e"
ARTICLE = "https://doi.org/10.3389/fimmu.2022.1034648"

# Each pair's records are ordered left, right, as in both the figure and the
# matching dot plot. XY coordinates below are native figure pixels, not PDF
# points.
# Scores are reconstructed from the orange centers using the vertical axis
# ticks.
# Bar width is reported only as approximate figure calibration.
FIGURES = [
    (
        1,
        6,
        (2835, 3626),
        (2628.5, 3336.0, 80),
        100,
        [
            ((0, 1318, 1306, 2195), 3070.5, 30, 169),
            ((1538, 1305, 2835, 2200), 3124.0, 24, 165),
        ],
    ),
    (
        2,
        7,
        (2835, 3919),
        (1960.0, 2444.0, 60),
        100,
        [
            ((0, 948, 1063, 1694), 2170, 34, 123),
            ((1352, 948, 2422, 1694), 2170, 34, 123),
        ],
    ),
    (
        3,
        9,
        (3806, 5503),
        (1456.0, 2149.0, 60),
        200,
        [
            ((260, 1320, 1100, 2418), 1849.0, 26, 85),
            ((1398, 1320, 2295, 2418), 1837.5, 27, 101),
        ],
    ),
    (
        4,
        10,
        (2835, 3860),
        (2826.0, 3582.5, 80),
        100,
        [
            ((0, 1488, 1338, 2407), 3318.0, 28, 160),
            ((1503, 1488, 2835, 2407), 3261.5, 34, 160),
        ],
    ),
    (
        5,
        11,
        (2835, 3741),
        (2706.5, 3355.5, 80),
        100,
        [
            ((0, 1455, 1320, 2372), 2967, 48, 114),
            ((1510, 1454, 2835, 2372), 2950, 50, 115),
        ],
    ),
]


def main():
    """Verify the published figure and crop its named mouse colon fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        help="Directory for the source article, PNGs and manifest",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch the published PDF if missing",
    )
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    source_pdf = directory / "article.pdf"
    if not source_pdf.exists() and args.fetch:
        with urllib.request.urlopen(SOURCE, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError(
                "The downloaded source PDF has a different checksum."
            )
        source_pdf.write_bytes(data)
    if hashlib.sha256(source_pdf.read_bytes()).hexdigest() != SHA256:
        raise ValueError(
            "Figure coordinates require the original published PDF."
        )

    reader = PdfReader(source_pdf)
    directory.joinpath("fields").mkdir(exist_ok=True)
    rows = []
    for fig, page_no, size, (
        axis_max_y,
        zero_y,
        axis_max,
    ), scale_um, samples in FIGURES:
        images = reader.pages[page_no - 1].images
        if len(images) != 1 or images[0].image.size != size:
            raise ValueError(f"Unexpected source image at page {page_no}.")
        page = images[0].image.convert("RGB")
        for side, (box, dot_y, ordinal, bar_px) in zip(("L", "R"), samples):
            measured = axis_max * (zero_y - dot_y) / (zero_y - axis_max_y)
            if abs(measured - ordinal) > 0.15 or not math.isfinite(measured):
                raise ValueError(
                    f"Inspect the plotted point for Fig. {fig} {side}."
                )
            image = page.crop(box)
            # The single internal corner lies wholly on white slide background.
            # Cut only the cropped remnant of the genotype text in Fig. 3.
            if fig == 3:
                width = (330 if side == "L" else 1476) - box[0]
                ImageDraw.Draw(image).rectangle(
                    (0, 0, width - 1, 1669 - box[1]), fill="white"
                )
            sample_id = f"Dicker2022_F{fig}_{side}"
            filename = f"fields/{sample_id}.png"
            image.save(directory / filename)
            dss = fig == 3
            rows.append(
                dict(
                    sample_id=sample_id,
                    mouse_id="",
                    published_mouse_key=sample_id,
                    image=filename,
                    source="Dicker_2022",
                    source_doi=ARTICLE,
                    figure=f"Fig{fig}{'C' if dss else 'B'}",
                    side=side,
                    label_figure=f"Fig{fig}{'D_colon' if dss else 'C'}",
                    histology_score=ordinal,
                    label_scope="four_sites_from_same_mouse_colon",
                    score_max=48 if dss else 72,
                    segment="distal_colon" if dss else "middle_colon",
                    orientation="transverse_ring"
                    if dss
                    else "longitudinal_opened_colon_field",
                    model="DSS" if dss else "T_cell_transfer",
                    split="external_figure_examples_only",
                    source_file="article.pdf",
                    pdf_page=page_no,
                    left=box[0],
                    top=box[1],
                    right=box[2],
                    bottom=box[3],
                    bar_um=scale_um,
                    bar_native_px=bar_px,
                    approximate_um_per_pixel=scale_um / bar_px,
                    point_center_y=dot_y,
                    axis_zero_y=zero_y,
                    axis_top_y=axis_max_y,
                    axis_top_value=axis_max,
                    digitized_unrounded=f"{measured:.3f}",
                    license="CC BY",
                    image_sha256=hashlib.sha256(
                        (directory / filename).read_bytes()
                    ).hexdigest(),
                )
            )
    with (directory / "fields.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Prepared {len(rows)} source-linked images and labels.")


if __name__ == "__main__":
    main()
