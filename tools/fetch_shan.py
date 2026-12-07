"""Download the 14 manually outlined Shan et al. sections from OSF."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


OSF = "https://osf.io/s93hw/"
ARCHIVE_URL = (
    "https://files.osf.io/v1/resources/s93hw/providers/osfstorage/"
    "5fac2590b07c3000090d7f1e"
)
ARCHIVE_SHA = (
    "ab77464c9579af19afdee8fc772ac261dd3607bad21238967841d204ddbe0213"
)
ARCHIVE_BYTES = 3291472950
RANGE_START = 2908696900
TAIL_SHA = "1115122e0c00ce9009a5554f28313600d487592386e0eb89c7c20944dfa648ba"
DOI = "https://doi.org/10.1371/journal.pone.0252429"
SPLITS = {
    "002": "train",
    "005": "train",
    "016": "train",
    "013": "val",
    "077": "val",
    "079": "test",
    "083": "test",
}
MEMBERS = ("crop.png", "gland_anno.json", "mucosa_anno.json")


def digest(path):
    """Compute SHA-256 for an archive, image, or annotation file."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def get_archive(root, archive):
    """Validate a full OSF archive or fetch its verified manual-data suffix."""
    if archive is not None:
        if (
            archive.stat().st_size != ARCHIVE_BYTES
            or digest(archive) != ARCHIVE_SHA
        ):
            raise ValueError(
                (
                    "The complete archive does not match OSF "
                    "public_data.zip version 1."
                )
            )
        return archive
    tail = root / "train-tail.bin"
    if tail.exists():
        if (
            tail.stat().st_size == ARCHIVE_BYTES - RANGE_START
            and digest(tail) == TAIL_SHA
        ):
            return tail
        raise ValueError(
            f"Existing archive suffix failed integrity check: {tail}"
        )
    request = urllib.request.Request(
        ARCHIVE_URL + "?direct&range=manualshantail",
        headers={"Range": f"bytes={RANGE_START}-{ARCHIVE_BYTES - 1}"},
    )
    with tempfile.TemporaryDirectory(dir=root) as staging:
        pending = Path(staging) / tail.name
        with urllib.request.urlopen(request, timeout=180) as response:
            expected = (
                f"bytes {RANGE_START}-{ARCHIVE_BYTES - 1}/{ARCHIVE_BYTES}"
            )
            if (
                response.status != 206
                or response.headers.get("Content-Range") != expected
            ):
                raise RuntimeError(
                    (
                        "OSF did not return the requested ZIP byte "
                        "range. Use --archive."
                    )
                )
            with pending.open("wb") as target:
                shutil.copyfileobj(response, target, 1 << 20)
        if (
            pending.stat().st_size != ARCHIVE_BYTES - RANGE_START
            or digest(pending) != TAIL_SHA
        ):
            raise ValueError(
                (
                    "The downloaded OSF byte range failed its SHA-256 "
                    "integrity check."
                )
            )
        pending.replace(tail)
    return tail


def build_mask(source, width, height, path):
    """Rasterize each native polygon as in OSF's 1.check data.ipynb."""
    outlines = json.loads(source.read_text(encoding="utf-8"))
    mask = np.zeros((height, width), dtype=np.uint8)
    for entry in outlines.values():
        points = np.asarray(entry["coors"])
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError(f"Invalid polygon in {source}")
        if not np.issubdtype(points.dtype, np.integer):
            raise ValueError(
                f"Expected native integer polygon coordinates in {source}"
            )
        cv2.fillPoly(mask, [points.astype(np.int32)], 255)
    Image.fromarray(mask).save(path)


def prepare(root, archive):
    """Extract annotated sections and write masks and provenance."""
    manual = root / "manual"
    manual.mkdir(exist_ok=True)
    rows = []
    with zipfile.ZipFile(archive) as bundle:
        # ZIP central directory is at EOF. All 14 requested members lie in the
        # byte-range suffix.
        names = set(bundle.namelist())
        samples = sorted(
            name.split("/")[2]
            for name in names
            if re.fullmatch(
                r"public_data/trainData/DSS-2018-28-"
                r"\d{3}_[^/]+/gland_anno\.json",
                name,
            )
        )
        if len(samples) != 14:
            raise ValueError(
                (
                    "Unexpected number of manually annotated sections in "
                    "the pinned release."
                )
            )
        for sample in samples:
            folder = manual / sample
            folder.mkdir(exist_ok=True)
            prefix = "public_data/trainData/" + sample + "/"
            mouse = sample.split("_")[0]
            row = {
                "sample_id": sample,
                "mouse_id": mouse,
                "split": SPLITS[mouse[-3:]],
                "source_partition": "trainData",
                "source_directory": prefix,
                "organ": "mouse colon",
                "anatomic_site": "",
                "treatment": "",
                "section_histology_grade": "",
                "mpp_x": 0.5,
                "mpp_y": 0.5,
            }
            with tempfile.TemporaryDirectory(dir=root) as staging:
                stage = Path(staging)
                for name in MEMBERS:
                    # ZipExtFile verifies the original CRC on reading to EOF.
                    with (
                        bundle.open(prefix + name) as source,
                        (stage / name).open("wb") as target,
                    ):
                        shutil.copyfileobj(source, target)
                with Image.open(stage / "crop.png") as im:
                    width, height = im.size
                    im.verify()
                row["width_px"], row["height_px"] = width, height
                for name in ("gland", "mucosa"):
                    build_mask(
                        stage / (name + "_anno.json"),
                        width,
                        height,
                        stage / (name + "_mask.png"),
                    )
                outputs = {
                    "image": "crop.png",
                    "gland_annotation": "gland_anno.json",
                    "mucosa_annotation": "mucosa_anno.json",
                    "gland_mask": "gland_mask.png",
                    "mucosa_mask": "mucosa_mask.png",
                }
                for key, name in outputs.items():
                    row[key] = (folder / name).relative_to(root).as_posix()
                    row[key + "_sha256"] = digest(stage / name)
                    (stage / name).replace(folder / name)
            rows.append(row)
    with tempfile.TemporaryDirectory(dir=root) as staging:
        manifest = Path(staging) / "manifest.csv"
        with manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        manifest.replace(root / manifest.name)
    provenance = {
        "title": "Gland Segmentation",
        "authors": "Shan D, Zheng J, Klimowicz A, Panzenbeck M, Liu Z, Feng D",
        "project": OSF,
        "article": DOI,
        "version": 1,
        "file": "https://osf.io/ubma9/",
        "archive_sha256_from_osf": ARCHIVE_SHA,
        "archive_bytes": ARCHIVE_BYTES,
        "range_start": RANGE_START,
        "range_sha256": TAIL_SHA,
        "downloaded_as": "complete_zip"
        if archive.stat().st_size == ARCHIVE_BYTES
        else "checked_zip_suffix",
        "metadata": "https://api.osf.io/v2/files/5fac2590b07c3000090d7f1e/",
        "annotation_example": "https://osf.io/9anjy/",
        "license": (
            "OSF project node_license was null; the article is CC BY. "
            "Fetch original data from OSF."
        ),
        "specimens": (
            "mouse_id inferred from the common section filename "
            "prefix. Manual image records omit per-case "
            "middle/distal site and treatment. Join separately "
            "sourced mouse-level treatment and epithelial-change "
            "values from the Fig. 9b tables prepared by "
            "fetch_shan_cohort.py."
        ),
        "calibration": (
            "Study reports 20x, 0.5 micrometers per pixel for the Aperio "
            "AT2 scans."
        ),
        "references": (
            "Manual author-provided polygons. Document completeness "
            "before treating unannotated tissue as negative."
        ),
        "labels": (
            "Raw per-crypt attributes retained verbatim in JSON. Blank "
            "attributes have no defined pathology class."
        ),
        "grading": (
            "No linked numeric section histology grades in these manual "
            "image records."
        ),
        "partition": (
            "All 14 samples are from source trainData. This project's "
            "split is for newly fit components only."
        ),
    }
    (root / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )


def main():
    """Read the verified OSF archive and prepare the annotated cohort."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination outside the software release",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help=(
            "Optional complete OSF public_data.zip, verified against OSF "
            "SHA-256"
        ),
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prepare(args.out, get_archive(args.out, args.archive))
    print(
        (
            "Prepared all 14 manually annotated sections: "
            f"{args.out / 'manifest.csv'}"
        )
    )


if __name__ == "__main__":
    main()
